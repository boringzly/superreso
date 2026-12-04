#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  printf 'Usage: bash k3s_train.sh GPU_NODE /absolute/data /absolute/runs [fit options...]\n' >&2
  exit 2
fi
node=$1
data=$2
runs=$3
shift 3
if [[ $data != /* || $runs != /* || $data == / || $runs == / || $data == "$runs" ]]; then
  printf 'Use separate absolute data and run directories on the GPU node.\n' >&2
  exit 2
fi
namespace=${SR_NAMESPACE:-default}
job=${SR_JOB_NAME:-dongying-x4-$(date -u +%Y%m%d-%H%M%S)}
runtime=${SR_RUNTIME_CLASS:-}
dry=${SR_DRY_RUN:-0}
source_dir=${SR_SOURCE_DIR:-}
if [[ -n $source_dir && ( $source_dir != /* || $source_dir == / ) ]]; then
  printf 'SR_SOURCE_DIR must be an absolute source directory on the GPU node.\n' >&2
  exit 2
fi

if [[ $dry == 1 ]]; then
  runtime=${runtime:-nvidia}
else
  gpus=$(k3s kubectl get node "$node" -o 'jsonpath={.status.allocatable.nvidia\.com/gpu}')
  if [[ ! $gpus =~ ^[0-9]+$ ]] || (( gpus < 2 )); then
    printf '%s does not expose two allocatable nvidia.com/gpu devices. Check the NVIDIA device plugin.\n' "$node" >&2
    exit 1
  fi
  if [[ -z $runtime ]]; then
    if k3s kubectl get runtimeclass nvidia >/dev/null 2>&1; then
      runtime=nvidia
    else
      runtime=default
    fi
  fi
fi

emit_job() {
  python3 - "$node" "$data" "$runs" "$namespace" "$job" "$runtime" "$source_dir" "$@" <<'PY'
import json
import sys

node, data, runs, namespace, job, runtime, source_dir, *options = sys.argv[1:]
program = '/opt/dongying_x4/train_2gpu.sh'
pod = {
    'automountServiceAccountToken': False,
    'restartPolicy': 'Never',
    'nodeSelector': {'kubernetes.io/arch': 'amd64'},
    'affinity': {'nodeAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': {'nodeSelectorTerms': [
        {'matchFields': [{'key': 'metadata.name', 'operator': 'In', 'values': [node]}]}
    ]}}},
    'containers': [{
        'name': 'trainer',
        'image': 'docker.io/library/dongying-superreso:x4-cu128',
        'imagePullPolicy': 'Never',
        'command': ['bash', program],
        'args': ['--data-root', '/data', '--output', '/runs/dy_x4', *options],
        'env': [{'name': 'HOME', 'value': '/tmp'}, {'name': 'OMP_NUM_THREADS', 'value': '2'}],
        'resources': {'limits': {'nvidia.com/gpu': 2}},
        'securityContext': {'allowPrivilegeEscalation': False, 'capabilities': {'drop': ['ALL']}},
        'volumeMounts': [
            {'name': 'data', 'mountPath': '/data', 'readOnly': True},
            {'name': 'runs', 'mountPath': '/runs'},
            {'name': 'shm', 'mountPath': '/dev/shm'},
        ],
    }],
    'volumes': [
        {'name': 'data', 'hostPath': {'path': data, 'type': 'Directory'}},
        {'name': 'runs', 'hostPath': {'path': runs, 'type': 'Directory'}},
        {'name': 'shm', 'emptyDir': {'medium': 'Memory', 'sizeLimit': '4Gi'}},
    ],
}
if runtime != 'default':
    pod['runtimeClassName'] = runtime
if source_dir:
    trainer = pod['containers'][0]
    trainer['command'] = ['bash', '/training-source/train_2gpu.sh']
    trainer['args'][0:0] = ['--pretrained', '/opt/dongying_x4/pretrained/swinir_s_x4.pth']
    trainer['volumeMounts'].append({'name': 'training-source', 'mountPath': '/training-source', 'readOnly': True})
    pod['volumes'].append({'name': 'training-source', 'hostPath': {'path': source_dir, 'type': 'Directory'}})
job_spec = {'apiVersion': 'batch/v1', 'kind': 'Job', 'metadata': {'name': job, 'namespace': namespace},
            'spec': {'backoffLimit': 0, 'template': {'spec': pod}}}
print(json.dumps(job_spec, ensure_ascii=False, indent=2))
PY
}

if [[ $dry == 1 ]]; then
  emit_job "$@"
else
  emit_job "$@" | k3s kubectl create -f -
  printf 'Follow logs: k3s kubectl -n %s logs -f job/%s\n' "$namespace" "$job"
fi
