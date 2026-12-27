# Deployment runbook — historical forecasting batch

**Status:** Production-oriented implementation and example configurations prepared; the batch was executed locally with the public historical data. Neither a Docker daemon nor the AWS/GCP CLI was available in the local verification environment. No image was built/pushed, no provider account or resource was created, and no cloud execution or paid service was tested. The following are deployment instructions to run in an authorized environment after reviewing costs and permissions.

## Architecture and choices

```text
Source revision -> Docker (linux/amd64) -> private image registry
                                          -> one short-lived task/job
Public historical CSVs -> data validation -> fixed-origin forecasts
                                            -> CSV/JSON metrics + SHA256 manifest
                                            -> optional private object storage
                                            -> structured event logs
```

This is a **batch job**, not a web API. It does not expose a network port, keep compute running after success, serve predictions online, or retrain on incoming observations. Input is the versioned historical dataset; future operational use should move licensed input data to a versioned object-storage dataset, add rolling validation and scheduling/monitoring. No private data or cloud credential belongs in an image. Before pushing any dataset-bearing image, verify the dataset license permits that distribution. The example uses a private registry, and copies only the three public data files already present in the repository.

One container handles both the Store 1/Dept 1 and aggregate benchmark, with one fixed 12-week holdout. Immutable output prefixes include a UTC/random run ID. Each run has a data summary, prediction tables, metric tables, split metadata, weekly sales and volatility reports, and a manifest recording input hashes, model settings, package versions and report hashes. No cloud upload happens unless `BATCH_OUTPUT_URI` or `--output-uri` is explicitly configured.

**Success contract.** Local computation emits a manifest only after all report files are created. When remote export is configured, the manifest is uploaded last and each object creation is conditional (never overwrite an existing object). Success is indicated by container exit code 0 **and** the remote manifest at the reported destination. If computation/upload fails, the job fails and partial reports may remain without a remote manifest; consumers should ignore incomplete prefixes. Use a new run ID for a retry. Credentials are resolved via the SDK's standard provider identity mechanism; no user secrets, service-account JSON or access key is required in Git or the container.

## 1. Local validation before paying for infrastructure

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Full historical batch with existing dependencies only, no cloud call.
python -m src.batch --output-dir reports/generated
# Optional shorter smoke run.
python -m src.batch --models mean_train naive_last seasonal_naive_52
```

Once Docker is available, test the proposed **same** image for both platforms:

```bash
docker build --platform linux/amd64 -t walmart-forecast-batch:local .
docker run --name walmart-batch-smoke --platform linux/amd64 \
    --network none walmart-forecast-batch:local \
    --models mean_train naive_last seasonal_naive_52
# Because --rm was omitted, the stopped container's output can be copied out.
docker cp walmart-batch-smoke:/tmp/walmart-reports ./local-batch-output
docker rm walmart-batch-smoke
```

Look for the `batch_completed` event, check the manifest SHA256 hashes against the copied report files, and repeat without the `--models` override to exercise ARIMA/Prophet. The batch image includes the optional SDK dependencies in [requirements-cloud.txt](../requirements-cloud.txt), but the offline runner neither initializes those SDKs nor needs them unless remote export is requested.

## 2. Google Cloud Run Jobs + Artifact Registry + Cloud Storage

This is the preferred simple GCP option for a short job with no server. Example uses Mumbai (`asia-south1`); choose an available region that fits your quota and budget. Review [Cloud Run jobs](https://docs.cloud.google.com/run/docs/create-jobs), [service identity](https://docs.cloud.google.com/run/docs/configuring/jobs/service-identity), [execute jobs](https://docs.cloud.google.com/run/docs/execute/jobs), [Cloud Storage object roles](https://docs.cloud.google.com/storage/docs/access-control/iam-roles) and [upload preconditions](https://docs.cloud.google.com/storage/docs/request-preconditions).

### Prerequisites and IAM

- Authorized, billing-enabled GCP project; Docker and authenticated gcloud CLI on your workstation.
- Administrator enables Cloud Run, Artifact Registry and Cloud Storage APIs, creates a **private** Docker repository and dedicated private results bucket in the same region. Enable uniform bucket-level access and public access prevention.
- Administrator creates a dedicated runtime service account. Give it `roles/storage.objectCreator` on the dedicated results bucket (no read, overwrite or delete required). The operator's own identity needs separate authorized read/list access to check results. The job operator needs Cloud Run Developer, Service Account User on the runtime identity, and Artifact Registry Reader; publishing the image requires Artifact Registry Writer. Resource creation/role binding requires additional admin permissions, **not** roles granted to the runtime identity.
- Same-project Artifact Registry keeps image-pull configuration simple. Do not generate/download a service-account key for the job.

Fill real values for your existing, authorized resources before running commands. Build from a clean, committed revision so the chosen image tag identifies the source. Verify the selected project, deployer, repository, service account and bucket first.

```bash
PROJECT_ID="replace-with-your-project-id"
REGION="asia-south1"
REPO="walmart-batch"
JOB="walmart-forecast"
SERVICE_ACCOUNT="walmart-batch@$PROJECT_ID.iam.gserviceaccount.com"
GCS_BUCKET="replace-with-your-private-bucket"
TAG="$(git rev-parse --short HEAD)"
IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/walmart:$TAG"

gcloud auth list
gcloud artifacts repositories describe "$REPO" --project "$PROJECT_ID" --location "$REGION"
gcloud storage buckets describe "gs://$GCS_BUCKET"
gcloud auth configure-docker "$REGION-docker.pkg.dev"

docker build --platform linux/amd64 -t "$IMAGE" .
docker push "$IMAGE"
```

### One controlled run

Create rather than silently update a same-named job. One task, one parallel execution, no automatic retries and a 15-minute **task** timeout are deliberately conservative trial settings.

```bash
gcloud run jobs create "$JOB" --project "$PROJECT_ID" --region "$REGION" \
  --image "$IMAGE" --cpu 1 --memory 2Gi --tasks 1 --parallelism 1 \
  --max-retries 0 --task-timeout 15m --service-account "$SERVICE_ACCOUNT" \
  --set-env-vars "GOOGLE_CLOUD_PROJECT=$PROJECT_ID,BATCH_OUTPUT_URI=gs://$GCS_BUCKET/walmart"

gcloud run jobs execute "$JOB" --project "$PROJECT_ID" --region "$REGION" --wait
```

Inspect the execution result and logs in Cloud Run; the structured `artifact_upload_completed` event gives the exact report prefix. Download the manifest and the matching CSV files with your authorized operator identity (replace the run ID from logs):

```bash
RUN_ID="replace-with-run-id-from-logs"
gcloud storage cp "gs://$GCS_BUCKET/walmart/$RUN_ID/manifest.json" .
gcloud storage cp "gs://$GCS_BUCKET/walmart/$RUN_ID/all_stores_metrics.csv" .
```

Without `BATCH_OUTPUT_URI`, job-container local files are ephemeral and not a durable retrieval mechanism. Logs can still display benchmark metrics, but all report files require bucket export or a deliberate alternative persistence scheme.

**Cleanup:** after checking/download of results, stop/cancel any unintended active execution, then delete only the trial job you created (`gcloud run jobs delete "$JOB" --project "$PROJECT_ID" --region "$REGION"`, review prompt). Remove the trial image(s) from Artifact Registry and dedicated output bucket contents when no longer needed, using the console after checking resource identifiers. Remove the demo service account's bucket grant and account if exclusive to this trial. Do not delete shared repositories, projects, service accounts or buckets. Check retained/soft-deleted objects and logs for storage charges.

## 3. AWS ECS Fargate task + ECR + S3

ECS Fargate can run a single Linux container until it exits without maintaining an ECS service, load balancer or always-on server. Use an account and region approved by your administrator. See [ECR image lifecycle](https://docs.aws.amazon.com/AmazonECR/latest/userguide/getting-started-cli.html), [Fargate requirements](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-tasks-services.html), [task execution role](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task_execution_IAM_role.html), [task IAM role](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task-iam-roles.html) and [run-task command](https://docs.aws.amazon.com/cli/latest/reference/ecs/run-task.html).

### Prerequisites and IAM

- Authorized AWS CLI session (use CLI SSO/federation when available), Docker, existing private ECR repo, ECS cluster, dedicated S3 report bucket with public access blocked, and pre-created CloudWatch log group with short retention.
- Administrator configures an ECS **execution role** trusted by `ecs-tasks.amazonaws.com` with `AmazonECSTaskExecutionRolePolicy` for ECR image pulls and log delivery; and separately a **task role** trusted by the same service, with scoped `s3:PutObject` on only the dedicated bucket `walmart/*` prefix (see [example policy](../deploy/s3-write-policy.example.json)). The SDK uses that task role. If your bucket's encryption requires KMS, ask your administrator to supply the appropriate scoped key permissions. Do not pass access keys to containers.
- Deployer requires permission for ECR push, ECS registration/run/describe and `iam:PassRole` for only those two role ARNs. Operator needs separate S3 read/list permission and CloudWatch log read access.
- Select a VPC subnet with approved outbound connectivity to the registry, logs and S3. The demo task has no inbound port; use a dedicated security group with no inbound rules. A public subnet with outbound Internet and a public IP is one simple trial option (IPv4 is charged); a private subnet should use approved NAT or endpoints (also may incur charges). Do not open inbound ports.

### Build and publish the trial image after a local smoke test

```bash
AWS_REGION="ap-south-1"
AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
REPO="walmart-batch"
CLUSTER="replace-with-existing-cluster"
S3_BUCKET="replace-with-dedicated-private-bucket"
TAG="$(git rev-parse --short HEAD)"
REGISTRY="$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
IMAGE="$REGISTRY/$REPO:$TAG"

aws sts get-caller-identity
aws ecr describe-repositories --repository-names "$REPO" --region "$AWS_REGION"
aws ecs describe-clusters --clusters "$CLUSTER" --region "$AWS_REGION"
aws ecr get-login-password --region "$AWS_REGION" | \
  docker login --username AWS --password-stdin "$REGISTRY"
docker build --platform linux/amd64 -t "$IMAGE" .
docker push "$IMAGE"
```

Use unique revision tags (prefer an immutable ECR repo or explicit digest after pushing). Never reuse an existing tag for a different image.

### Configure one Fargate batch task

Copy [ecs-task-definition.example.json](../deploy/ecs-task-definition.example.json) outside the repository, replace each `REPLACE_...` value with the verified image URI, two role ARNs, S3 bucket, pre-created log group and region; review before registering. The task requests 1 vCPU and 2 GiB memory, Linux/x86_64, the `awsvpc` network mode, and inherits the Docker entry point. This is a valid Fargate CPU/memory combination; see [task definitions](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task_definition_parameters.html). It creates no service and requests no public listening port.

```bash
cp deploy/ecs-task-definition.example.json /tmp/walmart-task.json
# Edit /tmp/walmart-task.json now. Confirm every placeholder is replaced:
grep "REPLACE_" /tmp/walmart-task.json  # must print nothing
python -m json.tool /tmp/walmart-task.json >/dev/null

TASK_DEF=$(aws ecs register-task-definition --cli-input-json file:///tmp/walmart-task.json \
  --region "$AWS_REGION" --query taskDefinition.taskDefinitionArn --output text)

SUBNET="subnet-REPLACE"
SG="sg-REPLACE"
# This example assumes the authorized public-subnet option described above.
# For a correctly routed private subnet use assignPublicIp=DISABLED.
RUN_JSON=$(aws ecs run-task --cluster "$CLUSTER" --task-definition "$TASK_DEF" \
  --region "$AWS_REGION" --launch-type FARGATE --count 1 \
  --network-configuration "awsvpcConfiguration={subnets=[$SUBNET],securityGroups=[$SG],assignPublicIp=ENABLED}")

printf '%s' "$RUN_JSON" | python -m json.tool
TASK_ARN=$(printf '%s' "$RUN_JSON" | python -c 'import json,sys; r=json.load(sys.stdin); assert not r.get("failures") and len(r["tasks"])==1, "Task not started cleanly"; print(r["tasks"][0]["taskArn"])')

aws ecs wait tasks-stopped --cluster "$CLUSTER" --tasks "$TASK_ARN" --region "$AWS_REGION"
aws ecs describe-tasks --cluster "$CLUSTER" --tasks "$TASK_ARN" --region "$AWS_REGION" \
  --query 'tasks[0].{Status:lastStatus,Reason:stoppedReason,Code:containers[0].exitCode}'
```

The waiter can time out; that is **not** proof the task stopped. Inspect state and stop a task exceeding the budgeted trial duration using `aws ecs stop-task --cluster "$CLUSTER" --task "$TASK_ARN" --region "$AWS_REGION"`. There is no scheduler or recurring task in this example. Review CloudWatch Logs for `batch_completed`/the artifact destination. Require the container exit code 0 and remote manifest; check actual destination using your operator permissions:

```bash
RUN_ID="replace-with-run-id-from-logs"
aws s3 cp "s3://$S3_BUCKET/walmart/$RUN_ID/manifest.json" . --region "$AWS_REGION"
aws s3 cp "s3://$S3_BUCKET/walmart/$RUN_ID/all_stores_metrics.csv" . --region "$AWS_REGION"
```

S3 uses conditional `PutObject` to prevent overwriting an existing report. See [S3 conditional writes](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/put_object.html).

**Cleanup:** verify that the trial task is stopped, deregister the specific demo task-definition revision (`aws ecs deregister-task-definition --task-definition "$TASK_DEF" --region "$AWS_REGION"`), delete unused demo images from the private ECR repository, remove copied/expired S3 run-specific outputs and demo CloudWatch log group/streams after downloading needed evidence, and remove the dedicated demo task role/policy and execution role only if they are unused. Keep all shared VPC, IAM, cluster, log and bucket resources. Check that no test resources, automatic schedules, or ongoing network resources remain billable.

## 4. Cost and operations

**Neither provider is guaranteed free.** Configure billing/budget alerts before trials, use one execution only, and check the actual region/account rates and quota. Alerts are not a universal spend cap. Never provision a database, VM, load balancer, NAT or scheduled workload solely for this demo.

- [Cloud Run pricing](https://cloud.google.com/run/pricing): job compute billed on allocated vCPU/memory during instance lifetime with a minimum billed minute; [Artifact Registry](https://cloud.google.com/artifact-registry/pricing), Cloud Storage operations/storage and logging/egress can add charges.
- [AWS Fargate pricing](https://aws.amazon.com/fargate/pricing/): Linux task billing includes image download through termination, with minimum one minute; ECR storage, S3 objects/requests, CloudWatch logs, network and public IPv4 are additional.
- Estimate one short run in the selected region using `max(actual seconds, 60) × (allocated vCPU × CPU rate + allocated GiB × RAM rate)`, then add registry, object-storage/requests, logs, transfer and networking. Actual runtime can be longer than local fit time; do not present this as a quoted amount. Use a budget and manual cleanup.
- Implement finite retention with approved bucket lifecycle policies, logging retention and registry cleanup; confirm object versioning/soft-delete policy. No lifecycle/deletion is configured by this code. Include input hash, output manifest, image tag/digest, split date and real execution logs in a deployment record once tested.

## Interview checklist

Explain why a batch job is cheaper/simpler here than a constantly running web service; what Docker layers include; how ECR differs from an ECS task; how Cloud Run Job service identity and ECS task role grant scoped output access; what the separate ECS execution role does; why manifests are published last; and how data integrity, chronological holdouts, failure detection and cleanup reduce operational mistakes. Present this accurately as **locally tested cloud-deployment preparation**, not as production AWS/GCP experience or a completed live deployment.
