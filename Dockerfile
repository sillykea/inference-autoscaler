FROM golang:1.26-alpine AS build
WORKDIR /src
COPY go.mod ./
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /mockvllm ./cmd/mockvllm

FROM gcr.io/distroless/static:nonroot
COPY --from=build /mockvllm /mockvllm
EXPOSE 8000
ENTRYPOINT ["/mockvllm"]
