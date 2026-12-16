# SAM 3.1 모델 아키텍처와 구현 범위

기본 체크포인트는 [facebook/sam3.1](https://huggingface.co/facebook/sam3.1)의
`sam3.1_multiplex.pt`다. [Meta 기준 구현](https://github.com/facebookresearch/sam3/tree/a922b94a49a24e442a452361d1cc661bd969d2f4)의
Object Multiplex 추적기와 이미지 모델을 로컬 PyTorch 모듈로 구성한다.
기존 SAM 3 코드의 기준 커밋과 모델 파일별 해시는 [models.lock.json](../models.lock.json)에
기록한다. 런타임은 로컬 자산만 읽는다.

## 전체 데이터 흐름

```text
upload bytes
  → PIL RGB decode / limit check
  → [1, 3, 1008, 1008] float32 normalize
  → ViTDet (32 blocks, 1024 channels, patch 14)
  → tri-neck FPN (256 channels, detection / interaction / propagation)
  ┬→ CLIP BPE (32 tokens) → VE text encoder (24 blocks)
  └→ geometry prompt encoder (text / positive-negative boxes / points)
  → 6-layer fusion encoder
  → 6-layer DETR decoder (200 object queries)
  → box + prompt dot-product scores + 288×288 masks
  → original-coordinate boxes / resized masks / COCO compressed RLE

video profile additionally:
  RGB prompt frame → shared ViT → three FPN branches
  ┬→ point or one positive box → static SAM prompt/mask head
  └→ text, negative box, or multi-box → detector mask prior → static SAM
  → group selected objects by 16 slots → encode anchor memory
  → next RGB frame → propagation FPN → memory attention → multiplex decoder
  → CPU binary mask/RLE at application boundary → frame-by-frame NDJSON
```

모든 이미지 API 좌표는 원본 이미지 pixel `xyxy`로 받고, detector 내부에서는
정규화된 `cxcywh`를 사용한다. 현재 native processor와 동일하게 입력을 1008px
정사각형으로 직접 resize한다. 따라서 letterbox offset은 없고, 원본 크기는 결과
mask/box를 복원하는 데만 사용한다.

## checkpoint 불변식

`sam3.1_multiplex.pt`는 평면 `state_dict`다. 로드하는 모듈별로 키, 텐서 모양,
dtype을 검사한다. 검출기와 대화형 헤드는 이미지와 비디오가 공유한다.

| 네임스페이스 | 텐서 수 | 사용 위치 |
|---|---:|---|
| `detector.*` | 1,166 | 공유 ViT, 세 FPN 분기, 텍스트·도형 프롬프트 검출기 |
| `tracker.model.interactive_sam_{prompt_encoder,mask_decoder}.*` | 148 | 이미지 보정과 비디오 시작 프레임의 대화형 마스크 헤드 |
| `tracker.model.*`의 나머지 | 309 | `MultiplexMemoryCore`의 메모리, 포인터, 전파 디코더 등 |

`image` 서비스는 대화형 헤드에 `interactivity_no_mem_embed` 한 개를 추가로
로드한다. `video`와 `all`은 1,623개 텐서를 모두 로드하며, `all`의 이미지 경로는
추적기의 같은 임베딩과 대화형 헤드를 재사용한다. 이미지 보정과 비디오 추적 모두
원시 마스크 품질 점수로 후보를 고르고 API 점수에 sigmoid를 적용한다.

## 코드 mapping

| 재구성 영역 | 프로젝트 파일 | 공식 기준 파일 |
|---|---|---|
| tensor container, RoPE, attention, box / position ops | `model/core/` | `model/{act_ckpt_utils,box_ops,data_misc,model_misc,position_encoding}.py`, `sam/{common,rope}.py` |
| vision backbone / FPN / visual-language combiner | `model/{vision,necks,vl_backbone}.py` | `model/{vitdet,necks,vl_combiner}.py` |
| tokenizer / text encoder | `model/{tokenizer,text_encoder}.py` | `model/{tokenizer_ve,text_encoder_ve}.py` |
| detector transformer and prompt/mask head | `model/core/{encoder,decoder,geometry,segmentation}.py` | `model/{encoder,decoder,geometry_encoders,maskformer_segmentation}.py` |
| image model / processor | `model/{image,builders}.py` | `model/{sam3_image,sam3_image_processor}.py` |
| tracker / memory / video assembly/predictor | `model/{memory,interactive,tracker,video_model,video_predictor}.py` | `model/{memory,sam3_tracker_*,sam3_video_*}.py`, `sam/{prompt_encoder,mask_decoder,transformer}.py` |
| Object Multiplex | `model/multiplex.py` | `model/{video_tracking_multiplex,multiplex_mask_decoder,multiplex_utils}.py` |

## 비디오 전파

1. 프롬프트 프레임은 ViT를 한 번 실행한다. 점과 단일 양성 박스는 대화형 헤드에
   직접 입력한다. 텍스트, 제외 영역 박스, 다중 박스는 검출기에서 최고 점수 마스크를
   골라 대화형 헤드의 입력으로 쓴다. 객체별로 마지막 프롬프트 결과를 보관한다.
2. 전파할 객체의 마지막 프롬프트 프레임이 같아야 한다. `object_ids` 순서대로
   16개씩 묶고 마지막 묶음의 빈자리를 채운다. 메모리 인코더는 16개의 마스크와
   각 마스크가 프롬프트에서 나온 것인지 나타내는 16개 채널을 입력받는다.
3. 이후 프레임은 전파용 FPN만 계산한다. 이미지와 마스크 메모리를 분리한
   cross-attention 뒤에 슬롯당 세 후보를 디코딩한다. 객체가 보이지 않으면
   부재 상태를 메모리에 기록하고 해당 객체를 그 프레임의 응답에서 생략한다.
4. 방향마다 시작 프레임과 최근 6개 프레임의 공간 메모리, 시작 프레임과 최근
   15개 프레임의 포인터를 유지한다. 새 프롬프트, 객체 삭제, 전파 재시작 시
   전파 기록을 비운다. `both`는 시작 프레임을 한 번만 전송한다.

서비스는 프롬프트당 한 객체를 등록한다. 공식 데모의 전파 중 자동 재검출,
객체 연결과 신규 등록은 포함하지 않는다. 디코딩, 세션 수명, 객체 ID, RLE,
NDJSON 처리는 애플리케이션이 담당한다. 재시작이나 OOM 복구 시 GPU 세션은 폐기한다.

## 기존 SAM 3.0 호환성

로컬에서 `SAM3_CHECKPOINT_FILENAME=sam3.pt`를 지정하면 기존 dual FPN 검출기,
148개 텐서의 대화형 헤드와 161개 텐서의 `TrackerMemoryCore`를 사용한다.
이 경로는 객체별로 독립된 메모리를 관리한다. 이미지·비디오 요청 형식은 동일하다.

## 실행 dtype 정책

checkpoint는 float32으로 CPU에서 검증한 뒤 GPU로 이동한다. RTX 4090 profile은
요청 실행 범위에만 `torch.autocast("cuda", dtype=torch.bfloat16)`을 적용한다.
SAM 3 ViT의 native `addmm` fast path가 bf16 input을 사용하므로, 이 context를
제외하면 float32 weight와 bf16 activation이 섞여 실행 실패할 수 있다. HTTP parsing,
session indexing, RLE serialization은 CUDA tensor를 만들지 않는다.
