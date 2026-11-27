.PHONY: test lint vuln promql manifests simulate build image

test:
	go test -race ./...

lint:
	test -z "$$(gofmt -l .)" && go vet ./...
	go run honnef.co/go/tools/cmd/staticcheck@v0.8.2 ./...

vuln:
	go run golang.org/x/vuln/cmd/govulncheck@v1.10.0 ./...

promql:
	python3 hack/check-promql.py

manifests:
	kubeconform -strict -summary -skip Kustomization -ignore-filename-pattern 'gateway\.json' \
		-schema-location default \
		-schema-location 'https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json' \
		deploy/

simulate:
	go run ./cmd/simulate

build:
	CGO_ENABLED=0 go build -o bin/mockvllm ./cmd/mockvllm

image:
	docker build -t inference-autoscaler/mockvllm .
