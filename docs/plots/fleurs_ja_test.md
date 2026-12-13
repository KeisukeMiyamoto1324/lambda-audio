## ベンチマーク（RTX PRO 6000, fleurs_ja_test.parquet）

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

### lambda-audio（batch size 1）

```console
$ python3 -m src.benchmark --model lambda-audio --checkpoint outputs/training/model.ckpt --input data/fleurs_ja_test.parquet --batch-size 1 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 6.05% Skipped: 0 0:00:00
Model name: lambda-audio
CER: 6.05%
Elapsed time: 217.49 seconds
```

### lambda-audio（batch size 16）

```console
$ python3 -m src.benchmark --model lambda-audio --checkpoint outputs/training/model.ckpt --input data/fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 6.05% Skipped: 0 0:00:00
Model name: lambda-audio
CER: 6.05%
Elapsed time: 30.95 seconds
```

### whisper（batch size 1）

```console
$ python3 -m src.benchmark --model whisper --input data/fleurs_ja_test.parquet --batch-size 1 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 5.83% Skipped: 0 0:00:00
Model name: whisper
CER: 5.83%
Elapsed time: 132.54 seconds
```

### whisper（batch size 16）

```console
$ python3 -m src.benchmark --model whisper --input data/fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 5.83% Skipped: 0 0:00:00
Model name: whisper
CER: 5.83%
Elapsed time: 67.25 seconds
```

### reazonspeech（batch size 1）

```console
$ python3 -m src.benchmark --model reazonspeech --input data/fleurs_ja_test.parquet --batch-size 1 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 15.09% Skipped: 0 0:00:00
Model name: reazonspeech
CER: 15.09%
Elapsed time: 31.90 seconds
```

### reazonspeech（batch size 16）

```console
$ python3 -m src.benchmark --model reazonspeech --input data/fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 15.04% Skipped: 0 0:00:00
Model name: reazonspeech
CER: 15.04%
Elapsed time: 11.15 seconds
```

### kotoba-whisper（batch size 1）

```console
$ python3 -m src.benchmark --model kotoba-whisper --input data/fleurs_ja_test.parquet --batch-size 1 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 7.35% Skipped: 0 0:00:00
Model name: kotoba-whisper
CER: 7.35%
Elapsed time: 106.67 seconds
```

### kotoba-whisper（batch size 16）

```console
$ python3 -m src.benchmark --model kotoba-whisper --input data/fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 7.35% Skipped: 0 0:00:00
Model name: kotoba-whisper
CER: 7.35%
Elapsed time: 62.08 seconds
```

### parakeet（batch size 1）

```console
$ python3 -m src.benchmark --model parakeet --input data/fleurs_ja_test.parquet --batch-size 1 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 5.94% Skipped: 0 0:00:00
Model name: parakeet
CER: 5.94%
Elapsed time: 47.24 seconds
```

### parakeet（batch size 16）

```console
$ python3 -m src.benchmark --model parakeet --input data/fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 5.94% Skipped: 0 0:00:00
Model name: parakeet
CER: 5.94%
Elapsed time: 13.22 seconds
```

### cohere-transcribe（batch size 1）

```console
$ python3 -m src.benchmark --model cohere-transcribe --input data/fleurs_ja_test.parquet --batch-size 1 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 4.36% Skipped: 0 0:00:00
Model name: cohere-transcribe
CER: 4.36%
Elapsed time: 156.63 seconds
```

### cohere-transcribe（batch size 16）

```console
$ python3 -m src.benchmark --model cohere-transcribe --input data/fleurs_ja_test.parquet --batch-size 16 --no-show-table
Inference ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 650/650 CER: 4.36% Skipped: 0 0:00:00
Model name: cohere-transcribe
CER: 4.36%
Elapsed time: 50.72 seconds
```
