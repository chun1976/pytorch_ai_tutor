# CPU smoke: executes the commands documented in README.md
.PHONY: smoke smoke-list test

smoke:
	scripts/smoke.sh

smoke-list:
	@sed -n 's/.*cd \([A-Za-z0-9_./-]*\).*/\1/p' README.md | sort -u

test:
	.env/bin/python -m pytest -q
