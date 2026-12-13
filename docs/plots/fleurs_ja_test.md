## 既存ベンチマーク（batch size 16）

### lambda-audio（batch size 16）

```console
$ python3 -m src.benchmark --model lambda-audio --checkpoint outputs/training/model.ckpt --input fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 6.05% Skipped: 0 0:00:00
Model name: lambda-audio
CER: 6.05%
Elapsed time: 20.75 seconds
```

### whisper（batch size 16）

```console
$ python3 -m src.benchmark --model whisper --checkpoint outputs/training/model.ckpt --input fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 5.83% Skipped: 0 0:00:00
Model name: whisper
CER: 5.83%
Elapsed time: 47.82 seconds
```

### reazonspeech（batch size 16）

```console
$ python3 -m src.benchmark --model reazonspeech --checkpoint outputs/training/model.ckpt --input fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 15.04% Skipped: 0 0:00:00
Model name: reazonspeech
CER: 15.04%
Elapsed time: 9.22 seconds
```

### kotoba-whisper（batch size 16）

```console
$ python3 -m src.benchmark --model kotoba-whisper --checkpoint outputs/training/model.ckpt --input fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 7.35% Skipped: 0 0:00:00
Model name: kotoba-whisper
CER: 7.35%
Elapsed time: 46.15 seconds
```

### parakeet（batch size 16）

```console
$ python3 -m src.benchmark --model parakeet --checkpoint outputs/training/model.ckpt --input fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 5.94% Skipped: 0 0:00:00
Model name: parakeet
CER: 5.94%
Elapsed time: 9.74 seconds
```

### cohere-transcribe（batch size 16）

```console
$ python3 -m src.benchmark --model cohere-transcribe --checkpoint outputs/training/model.ckpt --input fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 4.36% Skipped: 0 0:00:00
Model name: cohere-transcribe
CER: 4.36%
Elapsed time: 30.77 seconds
```

## Cohere Transcribe 2 / 2 Nano（FP32）

GPU は NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition。Elapsed time はモデル読み込み後の計測値です。

### cohere-transcribe-2（batch size 1）

```console
$ python3 -m src.benchmark --model cohere-transcribe-2 --input data/fleurs_ja_test.parquet --batch-size 1 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 2.76% Skipped: 0 0:00:00
Model name: cohere-transcribe-2
CER: 2.76%
Elapsed time: 264.98 seconds
```

### cohere-transcribe-2（batch size 16）

```console
$ python3 -m src.benchmark --model cohere-transcribe-2 --input data/fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 2.76% Skipped: 0 0:00:00
Model name: cohere-transcribe-2
CER: 2.76%
Elapsed time: 61.34 seconds
```

### cohere-transcribe-2-nano（batch size 1）

```console
$ python3 -m src.benchmark --model cohere-transcribe-2-nano --input data/fleurs_ja_test.parquet --batch-size 1 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 4.66% Skipped: 0 0:00:00
Model name: cohere-transcribe-2-nano
CER: 4.66%
Elapsed time: 149.61 seconds
```

### cohere-transcribe-2-nano（batch size 16）

```console
$ python3 -m src.benchmark --model cohere-transcribe-2-nano --input data/fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 4.66% Skipped: 0 0:00:00
Model name: cohere-transcribe-2-nano
CER: 4.66%
Elapsed time: 34.61 seconds
```
