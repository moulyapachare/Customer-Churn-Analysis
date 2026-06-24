# Convenience commands. On Windows without `make`, just run the python lines.

.PHONY: install eda train test api app clean

install:
	pip install -r requirements.txt

eda:
	python -m src.eda

train:
	python -m src.train

test:
	pytest -q

api:
	python app/api.py

app:
	streamlit run app/streamlit_app.py

clean:
	rm -f models/*.joblib reports/metrics.json reports/figures/*.png
