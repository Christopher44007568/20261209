.PHONY: test bench compile example clean

test:
	python3 -m unittest discover -s tests -v

bench:
	python3 bench/validate_clustering.py

compile:
	python3 -m compileall -q stable_clusters tests bench examples

example:
	python3 examples/quickstart.py

clean:
	rm -rf __pycache__ stable_clusters/__pycache__ tests/__pycache__ bench/__pycache__ examples/__pycache__ build dist *.egg-info

