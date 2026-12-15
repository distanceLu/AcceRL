// CUDA 13, Hopper. nvcc -std=c++17 -O3 -arch=sm_90 green_probe.cu -lcuda -o green_probe
// green_probe DEVICE both SMALL_SMS REPEATS
// green_probe DEVICE graph SMALL_SMS REPEATS  (standalone capture/launch test)
// green_probe DEVICE train|infer SMALL_SMS REPEATS SHARED_EMPTY_DIRECTORY
// green_probe DEVICE paired_train|paired_infer 16 6 SHARED_EMPTY_DIRECTORY
// Pre-created streams. Switching occurs between completed kernels.
// Independently split clients have no contractual guarantee of complementary masks.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {
using Tick = unsigned long long;
constexpr unsigned kBlocks = 8192, kWarps = 4, kIterations = 512;

struct Record {
    Tick first, last;
    unsigned sm_first, sm_last, sums[kWarps];
};

__device__ __forceinline__ Tick gpu_timer() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ unsigned sm_id() {
    unsigned id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id) :: "memory");
    return id;  // May be sparse or virtualized. Compare within an address space.
}

// Per-CTA intervals describe observed device time, which may include preemption.
// Both roles do the same bounded BF16 work on different inputs, with exact FP32
// integer accumulators. No timing loops, in-kernel barriers between CTAs, or CDP.
__global__ void tiles(Record *out, unsigned salt) {
    using namespace nvcuda;
    Record &r = out[blockIdx.x];
    const unsigned warp = threadIdx.x / 32;
    if (!threadIdx.x) {
        r.first = gpu_timer();
        r.sm_first = sm_id();
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(a, __float2bfloat16(float(1 + (blockIdx.x + salt) % 3)));
    wmma::fill_fragment(b, __float2bfloat16(float(1 + (warp + salt) % 3)));
    wmma::fill_fragment(c, 0.0f);
    #pragma unroll 8
    for (int k = 0; k < kIterations; ++k) wmma::mma_sync(c, a, b, c);
    unsigned sum = 0;
    #pragma unroll
    for (int i = 0; i < c.num_elements; ++i) sum += __float2uint_rn(c.x[i]);
    sum = __reduce_add_sync(0xffffffffu, sum);
    if (!(threadIdx.x % 32)) r.sums[warp] = sum;
    __syncthreads();
    if (!threadIdx.x) {
        r.sm_last = sm_id();
        r.last = gpu_timer();
    }
}

void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}
void check(CUresult rc, const char *op) {
    if (rc == CUDA_SUCCESS) return;
    const char *name = nullptr;
    cuGetErrorName(rc, &name);
    throw std::runtime_error(std::string(op) + ": " + (name ? name : "driver error") +
                             " (" + std::to_string(int(rc)) + ")");
}
void check(cudaError_t rc, const char *op) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(rc));
}
#define CUDA_OK(op) check((op), #op)

Tick host_ns() {
    timespec ts{};
    require(clock_gettime(CLOCK_MONOTONIC, &ts) == 0, "clock_gettime");
    return Tick(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}
void sleep_until(Tick t) {
    timespec ts{time_t(t / 1000000000ULL), long(t % 1000000000ULL)};
    int err;
    do { err = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr); } while (err == EINTR);
    require(!err, "clock_nanosleep");
}

// Each client writes one immutable arrival timestamp, then both use the same
// absolute release time. This coordination and output validation are untimed.
void rendezvous(const std::string &dir, const std::string &role, int phase, int trial) {
    const std::string prefix = dir + "/" + std::to_string(phase) + "-" + std::to_string(trial) + "-";
    const std::string peer = prefix + (role == "train" ? "infer" : "train");
    int fd = open((prefix + role).c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    require(fd >= 0, "use a fresh shared directory per client pair");
    const Tick mine = host_ns();
    const ssize_t n = write(fd, &mine, sizeof(mine));
    const int err = close(fd);
    require(n == sizeof(mine) && !err, "writing arrival timestamp");
    Tick other = 0;
    for (;;) {
        fd = open(peer.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd >= 0) {
            const ssize_t got = read(fd, &other, sizeof(other));
            close(fd);
            if (got == sizeof(other)) break;
        } else require(errno == ENOENT, "opening peer timestamp");
        require(host_ns() - mine < 15000000000ULL, "timeout waiting for peer");
        sleep_until(host_ns() + 100000ULL);
    }
    require(other && other <= host_ns(), "invalid peer timestamp");
    sleep_until(std::max(mine, other) + 3000000ULL);
}

struct Lane {
    CUgreenCtx green = nullptr;
    CUstream stream = nullptr;
    unsigned target = 0;
    Lane() = default;
    Lane(const Lane &) = delete;
    Lane &operator=(const Lane &) = delete;
    void init(CUdevice dev, unsigned full, CUdevResource *part) {
        if (!part) {
            target = full;
            CUDA_OK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
            return;
        }
        CUdevResourceDesc desc{};
        CUDA_OK(cuDevResourceGenerateDesc(&desc, part, 1));
        CUDA_OK(cuGreenCtxCreate(&green, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
        CUDA_OK(cuGreenCtxStreamCreate(&stream, green, CU_STREAM_NON_BLOCKING, 0));
        CUgreenCtx bound = nullptr;
        CUDA_OK(cuStreamGetGreenCtx(stream, &bound));
        require(bound == green, "unexpected green stream binding");
        CUdevResource actual{};
        CUDA_OK(cuGreenCtxGetDevResource(green, &actual, CU_DEV_RESOURCE_TYPE_SM));
        target = actual.sm.smCount;
        require(target == part->sm.smCount, "unexpected provisioned SM count");
    }
    ~Lane() {
        if (stream) cuStreamDestroy(stream);
        if (green) cuGreenCtxDestroy(green);
    }
};

struct Device {
    int ordinal, visible_sms;
    unsigned device_sms, min_sms, alignment;
    std::string uuid;
};

void submit(const Lane &lane, Record *buffer, unsigned salt, unsigned blocks = kBlocks) {
    tiles<<<blocks, 32 * kWarps, 0, lane.stream>>>(buffer, salt);
    CUDA_OK(cudaGetLastError());
}

void print_set(const std::set<Tick> &values) {
    std::cout << '[';
    bool comma = false;
    for (Tick v : values) {
        if (comma) std::cout << ',';
        std::cout << v;
        comma = true;
    }
    std::cout << ']';
}

void emit(const Device &gpu, const Lane &lane, const char *phase, int rep, unsigned salt,
          Record *buffer, Tick host_start, Tick host_end, unsigned blocks = kBlocks,
          const char *partition = nullptr) {
    std::vector<Record> records(blocks);
    CUDA_OK(cudaMemcpy(records.data(), buffer, sizeof(Record) * blocks, cudaMemcpyDeviceToHost));
    std::set<Tick> smids, bins;
    unsigned migrations = 0;
    uint32_t checksum = 2166136261u;
    Tick first = ULLONG_MAX, last = 0;
    for (unsigned i = 0; i < blocks; ++i) {
        const auto &v = records[i];
        require(v.first && v.last >= v.first, "CTA timestamp mismatch");
        first = std::min(first, v.first);
        last = std::max(last, v.last);
        smids.insert(v.sm_first);
        smids.insert(v.sm_last);
        bins.insert(v.first / 10000);
        bins.insert(v.last / 10000);
        migrations += (v.sm_first != v.sm_last);
        for (unsigned j = 0; j < kWarps; ++j) {
            const unsigned expected = 16 * 16 * 16 * kIterations * (1 + (i + salt) % 3) * (1 + (j + salt) % 3);
            require(v.sums[j] == expected, "BF16 tile checksum mismatch");
            checksum = (checksum ^ v.sums[j]) * 16777619u;
        }
    }
    require(last > first, "missing device timer interval");
    std::cout << "{\"device\":" << gpu.ordinal << ",\"uuid\":\"" << gpu.uuid << "\",\"pid\":" << getpid()
              << ",\"role\":\"" << (salt ? "infer" : "train") << "\",\"phase\":\"" << phase
              << "\",\"repeat\":" << rep << ",\"device_sms\":" << gpu.device_sms
              << ",\"visible_sms\":" << gpu.visible_sms << ",\"min_sms\":" << gpu.min_sms
              << ",\"alignment\":" << gpu.alignment << ",\"target_sms\":" << lane.target
              << ",\"green\":" << (lane.green ? "true" : "false") << ",\"start_ns\":" << first
              << ",\"end_ns\":" << last << ",\"host_start_ns\":" << host_start << ",\"host_end_ns\":" << host_end
              << ",\"checksum\":" << checksum << ",\"migrations\":" << migrations << ",\"smids\":";
    print_set(smids);
    std::cout << ",\"active_10us_bins\":";
    print_set(bins);
    if (partition)
        std::cout << ",\"blocks\":" << blocks << ",\"partition\":\"" << partition << "\"";
    std::cout << "}" << std::endl;
    require(bool(std::cout), "cannot write measurement");
}

// The capture stream and the launch stream are separate experimental factors.
// Both descriptors came from this process's single split, so compare observed
// SM IDs with same-process direct controls, never with another run's masks.
struct CapturedTile {
    cudaGraph_t source = nullptr;
    cudaGraphExec_t executable = nullptr;

    CapturedTile() = default;
    CapturedTile(const CapturedTile &) = delete;
    CapturedTile &operator=(const CapturedTile &) = delete;
    ~CapturedTile() {
        if (executable) cudaGraphExecDestroy(executable);
        if (source) cudaGraphDestroy(source);
    }

    void record(const Lane &lane, Record *buffer) {
        CUDA_OK(cudaStreamBeginCapture(lane.stream, cudaStreamCaptureModeThreadLocal));
        try {
            submit(lane, buffer, 1);
        } catch (...) {
            (void)cudaStreamEndCapture(lane.stream, &source);
            throw;
        }
        CUDA_OK(cudaStreamEndCapture(lane.stream, &source));
        size_t count = 0;
        CUDA_OK(cudaGraphGetNodes(source, nullptr, &count));
        require(count == 1, "expected one captured tile launch");
        cudaGraphNode_t node{};
        CUDA_OK(cudaGraphGetNodes(source, &node, &count));
        cudaGraphNodeType type{};
        CUDA_OK(cudaGraphNodeGetType(node, &type));
        require(type == cudaGraphNodeTypeKernel, "expected a kernel graph node");
        CUDA_OK(cudaGraphInstantiateWithFlags(&executable, source, 0));
    }
};

void graph_matrix(const Device &gpu, const Lane &small, const Lane &large,
                  const Lane &full, Record *buffer, int repeats) {
    const Lane *lanes[] = {&small, &large, &full};
    const std::string names[] = {"small", "large", "full"};
    CapturedTile graphs[3];
    for (int i = 0; i < 3; ++i) {
        std::cerr << "capture=" << names[i] << std::endl;
        graphs[i].record(*lanes[i], buffer);
    }
    // All launches are serial. The addresses, kernel, input, and graph
    // executables stay fixed. Clear device stamps outside each measurement
    // so a failed or empty replay cannot validate using an earlier result.
    for (int rep = -1; rep < repeats; ++rep) {
        for (int offset = 0; offset < 4; ++offset) {
            for (int item = 0; item < 3; ++item) {
                const int src = (item + rep + 1) % 3;
                const int dest = (src + (offset ? offset - 1 : 0)) % 3;
                const Lane &launch = *lanes[dest];
                const std::string phase = offset ? "graph_" + names[src] + "_to_" + names[dest]
                                                 : "direct_" + names[dest];
                if (rep < 0) std::cerr << "warmup=" << phase << std::endl;
                CUDA_OK(cudaMemsetAsync(buffer, 0, kBlocks * sizeof(Record), launch.stream));
                CUDA_OK(cuStreamSynchronize(launch.stream));
                const Tick start = host_ns();
                if (offset) CUDA_OK(cudaGraphLaunch(graphs[src].executable, launch.stream));
                else submit(launch, buffer, 1);
                CUDA_OK(cuStreamSynchronize(launch.stream));
                const Tick end = host_ns();
                if (rep >= 0) emit(gpu, launch, phase.c_str(), rep, 1, buffer, start, end);
            }
        }
    }
}

// Across clients neither local SM numbers nor independently chosen resources
// establish disjointness. Compare actual paired makespan under both assignments.
// The load-aware policy knows the next work size and measures an oracle upper
// bound on placement choices. There is no predictor or online training here.
void paired_matrix(const Device &gpu, const Lane equal[2], const Lane &small,
                   const Lane &large, const Lane &full, Record *buffer, unsigned salt,
                   int repeats, const std::string &dir) {
    const std::string role = salt ? "infer" : "train";
    auto measure = [&](int phase, const std::string &name, int rep, const Lane &lane,
                       const char *partition, unsigned blocks) {
        CUDA_OK(cudaMemsetAsync(buffer, 0, blocks * sizeof(Record), lane.stream));
        CUDA_OK(cuStreamSynchronize(lane.stream));
        rendezvous(dir, role, phase, rep);
        const Tick start = host_ns();
        submit(lane, buffer, salt, blocks);
        CUDA_OK(cuStreamSynchronize(lane.stream));
        const Tick end = host_ns();
        emit(gpu, lane, name.c_str(), rep, salt, buffer, start, end, blocks, partition);
    };

    // A and B are symmetrical resources from the same split in this process.
    // Sequence indices rotate between rounds; rendezvous keys are stable.
    const char *control[] = {"same_aa", "split_ab", "split_ba", "same_bb"};
    for (int rep = 0; rep < repeats; ++rep) {
        for (int j = 0; j < 4; ++j) {
            const int arm = (j + rep) % 4;
            const int lane = salt ? (arm & 1) : (arm >> 1);
            measure(arm, control[arm], rep, equal[lane], lane ? "b" : "a", kBlocks);
        }
    }

    // Each policy faces one train-heavy and one infer-heavy stage per round.
    // Swap stage order in alternate rounds and rotate the tested policy.
    const std::string policy[] = {"full", "static_train", "static_infer", "dynamic"};
    for (int rep = 0; rep < repeats; ++rep) {
        for (int j = 0; j < 4; ++j) {
            const int arm = (j + rep) % 4;
            for (int order = 0; order < 2; ++order) {
                const unsigned heavy = (rep + order) % 2;  // 0 train, 1 infer
                const bool use_large = (arm == 1 && !salt) || (arm == 2 && salt) ||
                                       (arm == 3 && salt == heavy);
                const Lane &lane = !arm ? full : (use_large ? large : small);
                const char *part = !arm ? "full" : (use_large ? "large" : "small");
                const std::string name = policy[arm] + (heavy ? "_infer" : "_train");
                measure(4 + 2 * arm + heavy, name, rep, lane, part,
                        salt == heavy ? 4 * kBlocks : kBlocks);
            }
        }
    }
}

int integer(const char *s, int low, int high) {
    char *end = nullptr;
    const long n = std::strtol(s, &end, 10);
    require(end != s && !*end && low <= n && n <= high, "invalid integer argument");
    return int(n);
}

int run(int argc, char **argv) {
    require(argc >= 3 && argc <= 6, "usage: green_probe DEVICE ROLE [SMALL_SMS REPEATS [SYNC_DIR]]");
    const std::string mode = argv[2];
    const bool both = mode == "both";
    const bool graph_mode = mode == "graph";
    const bool paired = mode == "paired_train" || mode == "paired_infer";
    require(((both || graph_mode) && argc <= 5) ||
            ((mode == "train" || mode == "infer" || paired) && argc == 6 && argv[5][0]),
            "use both, graph, or a train/infer or paired_train/paired_infer pair with a shared directory");
    const int ordinal = integer(argv[1], 0, 63);
    const unsigned request = argc >= 4 ? integer(argv[3], 1, 128) : 16;
    const int repeats = argc >= 5 ? integer(argv[4], 1, 24) : 5;
    require(!paired || request == 16, "paired controls require 16 SMs per small partition");
    CUDA_OK(cuInit(0));
    CUDA_OK(cudaSetDevice(ordinal));
    CUDA_OK(cudaFree(nullptr));
    CUdevice dev{};
    CUDA_OK(cuDeviceGet(&dev, ordinal));
    CUuuid uuid{};
    CUDA_OK(cuDeviceGetUuid(&uuid, dev));
    Device gpu{};
    gpu.ordinal = ordinal;
    for (int i = 0; i < 16; ++i) {
        char hex[3];
        std::snprintf(hex, sizeof(hex), "%02x", unsigned((unsigned char)uuid.bytes[i]));
        if (i == 4 || i == 6 || i == 8 || i == 10) gpu.uuid += '-';
        gpu.uuid += hex;
    }
    CUDA_OK(cudaDeviceGetAttribute(&gpu.visible_sms, cudaDevAttrMultiProcessorCount, ordinal));
    CUdevResource root{}, first{}, rest{};
    CUDA_OK(cuDeviceGetDevResource(dev, &root, CU_DEV_RESOURCE_TYPE_SM));
    gpu.device_sms = root.sm.smCount;
    gpu.min_sms = root.sm.minSmPartitionSize;
    gpu.alignment = root.sm.smCoscheduledAlignment;
    require(request < gpu.device_sms / 2, "small partition must be below half the device");
    unsigned groups = 1;
    CUDA_OK(cuDevSmResourceSplitByCount(&first, &groups, &root, &rest, 0, request));
    require(groups == 1 && first.sm.smCount >= request && first.sm.smCount < rest.sm.smCount &&
            first.sm.smCount + rest.sm.smCount == gpu.device_sms, "invalid SM split");
    Lane full[2], small, large;
    full[0].init(dev, gpu.device_sms, nullptr);
    full[1].init(dev, gpu.device_sms, nullptr);
    small.init(dev, gpu.device_sms, &first);
    large.init(dev, gpu.device_sms, &rest);
    Lane equal[2];
    if (paired) {
        CUdevResource halves[2]{};
        unsigned count = 2;
        CUDA_OK(cuDevSmResourceSplitByCount(halves, &count, &root, nullptr, 0, request));
        require(count == 2 && small.target == request && halves[0].sm.smCount == request &&
                halves[1].sm.smCount == request, "unavailable equal-size SM groups");
        for (int i = 0; i < 2; ++i) equal[i].init(dev, gpu.device_sms, &halves[i]);
    }
    const unsigned capacity = paired ? 4 * kBlocks : kBlocks;
    Record *buffers[2]{};
    for (int i = 0; i < 2; ++i) {
        CUDA_OK(cudaMalloc(&buffers[i], capacity * sizeof(Record)));
        submit(full[i], buffers[i], i, capacity);
        CUDA_OK(cuStreamSynchronize(full[i].stream));
        Lane &part = i ? small : large;
        submit(part, buffers[i], i, capacity);
        CUDA_OK(cuStreamSynchronize(part.stream));
        if (paired) {
            submit(equal[i], buffers[i], i);
            CUDA_OK(cuStreamSynchronize(equal[i].stream));
        }
    }
    std::cerr << "READY pid=" << getpid() << " uuid=" << gpu.uuid << std::endl;
    sleep_until(host_ns() + 1500000000ULL);  // Allow the supervisor to inspect MPS membership.
    if (graph_mode) {
        graph_matrix(gpu, small, large, full[1], buffers[1], repeats);
        for (auto *p : buffers) CUDA_OK(cudaFree(p));
        return 0;
    }
    if (paired) {
        const unsigned salt = mode == "paired_infer" ? 1 : 0;
        paired_matrix(gpu, equal, small, large, full[salt], buffers[salt], salt, repeats, argv[5]);
        for (auto *p : buffers) CUDA_OK(cudaFree(p));
        return 0;
    }
    const char *names[] = {"full", "train_large", "infer_large", "train_large_again"};
    for (int phase = 0; phase < 4; ++phase) {
        Lane *lanes[] = {&full[0], &full[1]};
        if (phase) {
            lanes[0] = phase == 2 ? &small : &large;
            lanes[1] = phase == 2 ? &large : &small;
        }
        for (int rep = 0; rep < repeats; ++rep) {
            if (!both) rendezvous(argv[5], mode, phase, rep);
            const int i = both ? rep % 2 : int(mode == "infer");
            const Tick start = host_ns();
            submit(*lanes[i], buffers[i], i);
            if (both) submit(*lanes[1-i], buffers[1-i], 1-i);
            CUDA_OK(cuStreamSynchronize(lanes[i]->stream));
            if (both) CUDA_OK(cuStreamSynchronize(lanes[1-i]->stream));
            const Tick end = host_ns();
            if (mode != "infer") emit(gpu, *lanes[0], names[phase], rep, 0, buffers[0], start, end);
            if (mode != "train") emit(gpu, *lanes[1], names[phase], rep, 1, buffers[1], start, end);
        }
    }
    for (auto *p : buffers) CUDA_OK(cudaFree(p));
    return 0;
}
}  // namespace

int main(int argc, char **argv) {
    try { return run(argc, argv); }
    catch (const std::exception &e) {
        std::cerr << "green_probe: " << e.what() << std::endl;
        return 1;
    }
}
