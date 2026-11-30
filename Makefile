.PHONY: install train test lint run bench docker
install: ; pip install -r requirements-dev.txt
train:   ; python -m training.train
test:    ; pytest -q
lint:    ; ruff check .
run:     ; uvicorn app.main:app --reload
bench:   ; python bench/bench_inproc.py && python bench/bench.py
docker:  ; docker compose up --build
