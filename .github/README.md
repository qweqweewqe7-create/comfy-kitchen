# comfy-kitchen — RDNA4 (gfx12) 튜닝 브랜치

`rdna4` 브랜치는 upstream `main` 위에 Radeon RX 9000(gfx1200·gfx1201)용 HIP 커널 튜닝을 얹은 것입니다.

- WMMA INT8/FP8 GEMM 타일(128x256, 256x256 row-major 등), 작은 M 타일 재조정
- INT8·Sol·SageAttention 어텐션 커널의 staging/LDS 개선
- ConvRot INT8 양자화, AdaLN/RMS-AdaLN, RMS+RoPE 벡터화 융합 커널

이 브랜치를 쓰는 ComfyUI 포터블과 공식 포터블 비교 수치는
https://github.com/qweqweewqe7-create/ComfyUI/tree/rdna4 에 있습니다.

원래 README는 [README.md](../README.md)에 그대로 있습니다. 라이선스는 upstream과 같은 Apache-2.0입니다.
