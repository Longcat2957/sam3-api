# SAM 3 모델 아키텍처와 재구성 경계

이 문서는 `facebookresearch/sam3@46957e47805eaa273f4aa7bbbd25a88bca9108ce`를
기준으로 하는 native `sam3.pt` 추론 경로를 설명한다. 프로젝트 런타임은 공식
`sam3` package를 import하지 않는다. 필요한 수학 블록만 `sam3_api.model` 아래에
재구성하고, 각 적응 파일의 헤더에 원본 파일과 SAM License provenance를 남긴다.

## 전체 데이터 흐름

```text
upload bytes
  → PIL RGB decode / limit check
  → [1, 3, 1008, 1008] float32 normalize
  → ViTDet (32 blocks, 1024 channels, patch 14)
  → dual FPN (256 channels; detector + optional interactive SAM branch)
  ┬→ CLIP BPE (32 tokens) → VE text encoder (24 blocks)
  └→ geometry prompt encoder (text / positive-negative boxes / points)
  → 6-layer fusion encoder
  → 6-layer DETR decoder (200 object queries)
  → box + prompt dot-product scores + 288×288 masks
  → original-coordinate boxes / resized masks / COCO compressed RLE

video profile additionally:
  RGB frame → shared detector/interactive FPN
  ┬→ point or one positive box → static SAM prompt/mask head
  └→ text, negative box, or multi-box → detector mask prior → static SAM
  → memory encoder + temporal tracker (independent forward/backward banks)
  → CPU binary mask/RLE at application boundary → frame-by-frame NDJSON
```

모든 이미지 API 좌표는 원본 이미지 pixel `xyxy`로 받고, detector 내부에서는
정규화된 `cxcywh`를 사용한다. 현재 native processor와 동일하게 입력을 1008px
정사각형으로 직접 resize한다. 따라서 letterbox offset은 없고, 원본 크기는 결과
mask/box를 복원하는 데만 사용한다.

## checkpoint 불변식

`sam3.pt`는 wrapper가 없는 flat `state_dict`다.

| namespace | tensor 수 | 사용 위치 |
|---|---:|---|
| `detector.*` | 1,156 | image grounding 및 video detector |
| `tracker.*` | 309 | interactive image mask refinement 및 video tracking |

이미지의 non-interactive profile은 `detector.*`만 로드한다. 이 profile에서
`backbone.vision_backbone.sam2_convs.*` 22개는 checkpoint에는 있지만 interactive
FPN이 생성되지 않으므로 명시적인 allowlist로만 제외한다. 그 외 key, shape, dtype
차이는 startup failure다. video profile은 detector와 tracker를 모두 구성해 native
전체 state를 strict하게 검증한다.

## 코드 mapping

| 재구성 영역 | 프로젝트 파일 | 공식 기준 파일 |
|---|---|---|
| tensor container, RoPE, attention, box / position ops | `model/core/` | `model/{act_ckpt_utils,box_ops,data_misc,model_misc,position_encoding}.py`, `sam/{common,rope}.py` |
| vision backbone / FPN / visual-language combiner | `model/{vision,necks,vl_backbone}.py` | `model/{vitdet,necks,vl_combiner}.py` |
| tokenizer / text encoder | `model/{tokenizer,text_encoder}.py` | `model/{tokenizer_ve,text_encoder_ve}.py` |
| detector transformer and prompt/mask head | `model/core/{encoder,decoder,geometry,segmentation}.py` | `model/{encoder,decoder,geometry_encoders,maskformer_segmentation}.py` |
| image model / processor | `model/{image,builders}.py` | `model/{sam3_image,sam3_image_processor}.py` |
| tracker / memory / video assembly/predictor | `model/{memory,interactive,tracker,video_model,video_predictor}.py` | `model/{memory,sam3_tracker_*,sam3_video_*}.py`, `sam/{prompt_encoder,mask_decoder,transformer}.py` |

## v1 tracker memory 경계

비디오의 tracker checkpoint는 static SAM head와 temporal memory core로 명시적으로
나뉜다. 이 분리는 가중치를 중복해서 보유하기 위한 것이 아니라, image-only
interactive 경로와 video 경로가 같은 prompt/mask head를 서로 다른 방식으로
사용한다는 것을 코드에서 드러내기 위한 것이다.

| 소유 모듈 | tracker tensor 수 | 역할 |
|---|---:|---|
| `StaticInteractiveSAM` | 148 | point/box/prior-mask → mask logits, mask token, object score |
| `TrackerMemoryCore` | 161 | mask→spatial memory, no-memory/no-object embedding, object pointer, temporal RoPE cross-attention |

`partition_v1_video_tracker_state()`는 native checkpoint의 `tracker.` prefix를
제거한 뒤 이 둘을 겹치지 않게 나눈다. 특히 `no_mem_embed`는 image-only static
adapter에서는 head가 소유하지만, video에서는 첫 conditioning frame의 temporal
feature에도 쓰이므로 `TrackerMemoryCore`가 소유한다.

프레임 수준 호출 순서는 다음과 같다. Prompt frame은 먼저 temporal conditioning을
얻은 뒤 static SAM을 실행하고, 일반 propagated frame은 해당 방향의 memory bank로
conditioning한 뒤 static SAM을 실행한다.

```text
shared FPN frame features
  → TrackerMemoryCore.condition_current_features(...)
  → StaticInteractiveSAM.forward(...)
  → TrackerMemoryCore.build_frame_output(mask token/object score/mask logits)
  → object-local TrackerMemoryBank
       ├── forward conditioning/non-conditioning history
       └── backward conditioning/non-conditioning history
  → next frame in the selected temporal direction
```

이 계층은 `TrackerFrameOutput`, `TrackerMemoryBank`, `MemoryConditioningResult`만
반환한다. 비디오 디코드, 업로드, object ID, 세션 TTL, NDJSON은 이후 application
계층이 소유하므로 모델 코드가 FastAPI 상태를 알 필요가 없다.

`NativeVideoTrackerPredictor`는 이 model-side contract를 한 session-local state로
묶는다. text/negative/multiple-box prompt는 detector의 best mask를 dense static-SAM
prior로 연결하므로, HTTP가 허용한 prompt modality를 tracker 시작 시 버리지 않는다.
각 object의 forward/backward memory는 별개라서 양방향 전파가 서로의 causal history를
오염시키지 않는다. session에는 GPU tensor가 들어 있으므로 직렬화·복원하지 않으며,
OOM cleanup 또는 worker restart에서는 폐기한다.

`SAM3_SERVICE_MODE=all`은 video graph의 detector와 148-key static head를 image
concept/interactive 경로에도 재사용한다. 따라서 all worker가 같은 checkpoint
구성요소를 두 번 올리지는 않지만, 실제 target-GPU VRAM budget은 별도 인수 검증
대상이다.

## 의도적으로 제거한 분기

- Hugging Face download, `iopath`, `pkg_resources`
- train/eval dataset, loss, matcher, distributed/NCCL worker wrapper
- SAM 3.1 multiplex, Agent, notebook/UI
- FlashAttention-3, Triton/cc_torch, `torch.compile` 선택 경로
- UUID session wrapper, `psutil`, multiprocessing predictor

초기 native PyTorch 정확성 경로에서는 tracker hole filling을 `fill_hole_area=0`으로
두어 Triton/cc_torch를 요구하지 않는다. 이 선택이 비디오 최종 parity에 영향을
주는 경우에는 추가 dependency가 아니라 작은 local 후처리 구현과 fixture 비교로
해결한다.

## 실행 dtype 정책

checkpoint는 float32으로 CPU에서 검증한 뒤 GPU로 이동한다. RTX 4090 profile은
요청 실행 범위에만 `torch.autocast("cuda", dtype=torch.bfloat16)`을 적용한다.
SAM 3 ViT의 native `addmm` fast path가 bf16 input을 사용하므로, 이 context를
제외하면 float32 weight와 bf16 activation이 섞여 실행 실패할 수 있다. HTTP parsing,
session indexing, RLE serialization은 CUDA tensor를 만들지 않는다.
