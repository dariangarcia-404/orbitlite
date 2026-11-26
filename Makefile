# Reproduces everything under results/ from scratch. No downloads.
#   make all          full pipeline (~2.5 h on an Apple M5 Max, mostly the lr pilot and the data-efficiency sweep)
#   make quick        tiny end-to-end smoke run (~2 min), writes to quick/ instead of results/
PY      ?= python
RUN     := PYTHONUNBUFFERED=1 PYTHONPATH=src $(PY) -m orbitlite
JOBS    ?= 3

.PHONY: all data pretrain oracle pilot experiment export quantize qat bench report test lint quick clean

all: data pretrain oracle pilot experiment export quantize qat bench report

data:
	$(RUN) generate --profile full --out-dir data

pretrain:
	$(RUN) train --train data/source_train.npz --out runs/pretrain.pt --steps 10000 \
		--eval data/source_test.npz data/target_test.npz

# reference upper bound: the same model trained on 20k *labelled target* images
oracle:
	$(RUN) generate --domain target --n 20000 --seed 99 --out data/target_big.npz
	$(RUN) train --train data/target_big.npz --out runs/oracle.pt --steps 10000 --eval data/target_test.npz

# learning-rate selection on a validation split of the target pool (never the test set)
pilot:
	$(RUN) experiment --holdout 500 --fractions 0.05 1.0 --seeds 0 --jobs $(JOBS) \
		--lr-grid scratch=1e-3,2e-3,4e-3,8e-3,1.6e-2,3.2e-2,6.4e-2,1.28e-1 \
		synthetic_finetune=7.8125e-6,1.5625e-5,3.125e-5,6.25e-5,1.25e-4,2.5e-4,5e-4,1e-3,2e-3 \
		synthetic_mixed=7.8125e-6,1.5625e-5,3.125e-5,6.25e-5,1.25e-4,2.5e-4,5e-4,1e-3,2e-3 --out results/pilot.json

experiment:
	$(RUN) experiment --jobs $(JOBS)

export:
	$(RUN) export --ckpt runs/finetune/synthetic_finetune_f1_s0.pt --out runs/onnx/fp32.onnx

quantize:
	$(RUN) quantize --onnx runs/onnx/fp32.onnx --calib data/target_pool.npz --study

qat:
	$(RUN) qat --ckpt runs/finetune/synthetic_finetune_f1_s0.pt --replay "" --lr 6.25e-5 --steps 1000 --control

bench:
	$(RUN) bench --models runs/onnx --test data/target_test.npz --threads 1 4

report:
	$(RUN) report --results results

test:
	PYTHONPATH=src $(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

quick:
	$(RUN) generate --profile quick --out-dir quick/data
	$(RUN) train --train quick/data/source_train.npz --out quick/runs/pretrain.pt --steps 200 \
		--eval quick/data/source_test.npz quick/data/target_test.npz
	$(RUN) experiment --pool quick/data/target_pool.npz --test quick/data/target_test.npz \
		--pretrained quick/runs/pretrain.pt --out quick/results/data_efficiency.json \
		--synthetic quick/data/source_train.npz --save-dir quick/runs/finetune --fractions 0.1 1.0 \
		--seeds 0 --steps 100 --jobs 2
	$(RUN) export --ckpt quick/runs/finetune/synthetic_mixed_f1_s0.pt --out quick/runs/onnx/fp32.onnx
	$(RUN) quantize --onnx quick/runs/onnx/fp32.onnx --calib quick/data/target_pool.npz \
		--out-dir quick/runs/onnx --n-calib 32
	$(RUN) qat --ckpt quick/runs/finetune/synthetic_mixed_f1_s0.pt --train quick/data/target_pool.npz \
		--replay quick/data/source_train.npz --calib quick/data/target_pool.npz --n-calib 32 --steps 20 \
		--out-dir quick/runs/onnx --control
	$(RUN) bench --models quick/runs/onnx --test quick/data/target_test.npz --iters 60 --rounds 2 --bootstrap 20 \
		--out quick/results/bench.json
	$(RUN) report --results quick/results --data-dir quick/data --runs quick/runs

clean:
	rm -rf data runs quick
