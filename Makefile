# Reproduces everything under results/ from scratch. No downloads.
#   make all          full pipeline (~1 h on an Apple M5 Max, most of it the data-efficiency sweep)
#   make quick        tiny end-to-end smoke run (~2 min), writes to quick/ instead of results/
PY      ?= python
RUN     := PYTHONUNBUFFERED=1 PYTHONPATH=src $(PY) -m orbitlite
JOBS    ?= 3

.PHONY: all data pretrain experiment export quantize bench report test lint quick clean

all: data pretrain experiment export quantize bench report

data:
	$(RUN) generate --profile full --out-dir data

pretrain:
	$(RUN) train --train data/source_train.npz --out runs/pretrain.pt --steps 6000 \
		--eval data/source_test.npz data/target_test.npz

experiment:
	$(RUN) experiment --jobs $(JOBS)

export:
	$(RUN) export --ckpt runs/finetune/synthetic_pretrain_f1_s0.pt --out runs/onnx/fp32.onnx

quantize:
	$(RUN) quantize --onnx runs/onnx/fp32.onnx --calib data/target_pool.npz --study

bench:
	$(RUN) bench --models runs/onnx --test data/target_test.npz --threads 1 4

report:
	$(RUN) report --results results

test:
	PYTHONPATH=src $(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts

quick:
	$(RUN) generate --profile quick --out-dir quick/data
	$(RUN) train --train quick/data/source_train.npz --out quick/runs/pretrain.pt --steps 200 \
		--eval quick/data/source_test.npz quick/data/target_test.npz
	$(RUN) experiment --pool quick/data/target_pool.npz --test quick/data/target_test.npz \
		--pretrained quick/runs/pretrain.pt --out quick/results/data_efficiency.json \
		--save-dir quick/runs/finetune --fractions 0.1 1.0 --seeds 0 --steps 100 --jobs 2
	$(RUN) export --ckpt quick/runs/finetune/synthetic_pretrain_f1_s0.pt --out quick/runs/onnx/fp32.onnx
	$(RUN) quantize --onnx quick/runs/onnx/fp32.onnx --calib quick/data/target_pool.npz \
		--out-dir quick/runs/onnx --n-calib 32
	$(RUN) bench --models quick/runs/onnx --test quick/data/target_test.npz --iters 50 \
		--out quick/results/bench.json
	$(RUN) report --results quick/results --data-dir quick/data --runs quick/runs

clean:
	rm -rf data runs quick
