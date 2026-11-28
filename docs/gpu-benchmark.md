# Measuring a real GPU

The simulator's cost figures rest on three assumptions about a replica:
its throughput curve, its cold start and its price. This replaces the first
two with measurements on the instance type the NodePool uses. It takes about
an hour and costs a few dollars.

## What you need

- An AWS account with quota for one `g6.xlarge` (L4, 24 GB). New accounts
  often have a G-instance quota of 0: request 4 vCPUs of "Running On-Demand G
  and VT instances" in Service Quotas first, which can take a day.
- The AWS CLI, signed in, and an SSH key pair in the region.

## 1. Launch the instance

Use the Deep Learning Base AMI with the NVIDIA driver and Docker already
installed (search "Deep Learning Base OSS Nvidia Driver GPU AMI (Amazon
Linux 2023)" in the console, or look up its ID with SSM):

```bash
AMI=$(aws ssm get-parameter --region ap-southeast-2 \
  --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id \
  --query Parameter.Value --output text)
aws ec2 run-instances --region ap-southeast-2 --image-id "$AMI" --instance-type g6.xlarge \
  --key-name <your-key> --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=150,VolumeType=gp3}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=vllm-benchmark}]'
```

Note the time you ran it: the cold start is measured from here.

## 2. Measure the cold start

SSH in and start vLLM, timing until it answers health checks. This covers
the image pull and the weight download and load, which is what a
Karpenter-launched node does on every scale-up from zero:

```bash
start=$(date +%s)
docker run -d --name vllm --gpus all -p 8000:8000 --ipc=host \
  vllm/vllm-openai:v0.8.5 --model Qwen/Qwen2.5-7B-Instruct --served-model-name qwen2.5-7b \
  --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization 0.90
until curl -sf localhost:8000/health; do sleep 2; done
echo "ready after $(( $(date +%s) - start )) s"
```

The cold start to put in the simulator is the instance's boot time (from
step 1 until you could SSH in, typically 60 to 90 s) plus this figure.

## 3. Measure throughput

On the instance, with Go installed (`sudo dnf install -y golang`) and this
repo cloned:

```bash
go run ./cmd/benchmark -url http://localhost:8000 -model qwen2.5-7b
```

It runs 1, 4, 8, 16, 32 and 64 concurrent streams for a minute each, with
the simulator's mean prompt and answer lengths, and prints throughput and
time to first token at each level. It then fits the simulator's curve to the
measurements and prints the command to rerun the simulation:

```
go run ./cmd/simulate -tokens-per-sec <fitted> -half-batch <fitted> -cold-start <step 2> -gpu-hourly <price>
```

## 4. Stop paying

```bash
aws ec2 terminate-instances --region ap-southeast-2 --instance-ids <id>
```

## 5. Update the README

Replace the table under "What the policies cost" with the new run's
`-markdown` output, and change "These are assumptions, not measurements" to
say what was measured, on which instance, with which vLLM version.
