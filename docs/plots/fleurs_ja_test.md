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
