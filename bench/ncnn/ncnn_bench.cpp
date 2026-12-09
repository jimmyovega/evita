// Build (Arch: pacman -S ncnn): g++ -O2 -std=c++17 -fopenmp bench/ncnn/ncnn_bench.cpp -o ncnn_bench -lncnn
// ADR-0002 spike: ncnn (CPU and Vulkan) on the same generated conv stack as
// crates/evita-ml/examples/backend_bench.rs (same xorshift weights, same input).
//   ncnn_bench <size> <channels> <layers> <runs>
// Reference = ncnn CPU fp32. Prints load, first, median ms, GFLOP/s, max |diff|,
// and amdgpu VRAM+GTT in use (sysfs device totals).
#include <ncnn/net.h>
#include <ncnn/gpu.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;
static double ms(clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

static long amdgpu_mem_mib() {
    long total = -1;
    DIR *d = opendir("/sys/class/drm");
    if (!d) return -1;
    while (dirent *e = readdir(d)) {
        std::string n = e->d_name;
        if (n.rfind("card", 0) != 0 || n.find('-') != std::string::npos) continue;
        auto rd = [&](const char *f) -> long long {
            std::string p = "/sys/class/drm/" + n + "/device/" + f;
            FILE *fp = fopen(p.c_str(), "r");
            if (!fp) return -1;
            long long v = -1;
            if (fscanf(fp, "%lld", &v) != 1) v = -1;
            fclose(fp);
            return v;
        };
        long long v = rd("mem_info_vram_used"), g = rd("mem_info_gtt_used");
        if (v >= 0 && g >= 0) total = (total < 0 ? 0 : total) + (long)((v + g) >> 20);
    }
    closedir(d);
    return total;
}

struct Model {
    std::string param;
    std::vector<unsigned char> bin;
};

// Same weights as evita_ml::testmodel::ConvStack::to_onnx.
static Model build(int size, int ch, int layers) {
    uint64_t rng = 0x2545F4914F6CDD1Dull;
    auto next = [&]() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return (float)(rng >> 40) / (float)(1ull << 24) * 2.0f - 1.0f;
    };
    Model m;
    char buf[256];
    m.param = "7767517\n";
    snprintf(buf, sizeof buf, "%d %d\n", layers + 1, layers + 1);
    m.param += buf;
    snprintf(buf, sizeof buf, "Input in 0 1 in 0=%d 1=%d 2=3\n", size, size);
    m.param += buf;
    std::string prev = "in";
    for (int l = 0; l < layers; l++) {
        int cin = l == 0 ? 3 : ch, cout = l + 1 == layers ? 3 : ch;
        float scale = 1.0f / std::sqrt((float)(cin * 9));
        std::vector<float> w(cout * cin * 9), b(cout);
        for (auto &x : w) x = next() * scale;
        for (auto &x : b) x = next() * 0.01f;
        std::string out = l + 1 == layers ? "out" : "c" + std::to_string(l);
        int relu = l + 1 < layers ? 1 : 0; // ReLU fused into the conv
        snprintf(buf, sizeof buf, "Convolution conv%d 1 1 %s %s 0=%d 1=3 4=1 5=1 6=%zu 9=%d\n", l,
                 prev.c_str(), out.c_str(), cout, w.size(), relu);
        m.param += buf;
        uint32_t flag = 0; // raw float32 weights
        auto put = [&](const void *p, size_t n) {
            auto c = (const unsigned char *)p;
            m.bin.insert(m.bin.end(), c, c + n);
        };
        put(&flag, 4);
        put(w.data(), w.size() * 4);
        put(b.data(), b.size() * 4);
        prev = out;
    }
    return m;
}

struct Result {
    double load, first, median;
    std::vector<float> out;
    long mem;
};

static bool run(const Model &m, int size, bool vulkan, bool fp16, int runs, Result &r) {
    ncnn::Net net;
    net.opt.use_vulkan_compute = vulkan;
    net.opt.use_fp16_packed = fp16;
    net.opt.use_fp16_storage = fp16;
    net.opt.use_fp16_arithmetic = fp16;
    net.opt.use_bf16_storage = false;
    net.opt.num_threads = 8;
    auto t = clk::now();
    if (net.load_param_mem(m.param.c_str()) != 0) return false;
    if (net.load_model(m.bin.data()) <= 0) return false;
    // Weights upload happens in load_model for Vulkan.
    r.load = ms(clk::now() - t);

    ncnn::Mat in(size, size, 3);
    size_t n = (size_t)3 * size * size;
    for (size_t i = 0; i < n; i++) ((float *)in.data)[i] = (float)((i * 7919) % 1000) / 1000.0f;

    auto once = [&](ncnn::Mat &o) {
        ncnn::Extractor ex = net.create_extractor();
        ex.input("in", in);
        return ex.extract("out", o) == 0;
    };
    ncnn::Mat o;
    t = clk::now();
    if (!once(o)) return false;
    r.first = ms(clk::now() - t);
    std::vector<double> ts;
    for (int i = 0; i < runs; i++) {
        ncnn::Mat o2;
        t = clk::now();
        once(o2);
        ts.push_back(ms(clk::now() - t));
    }
    std::sort(ts.begin(), ts.end());
    r.median = ts[ts.size() / 2];
    r.mem = amdgpu_mem_mib();
    r.out.assign((float *)o.data, (float *)o.data + n);
    return true;
}

int main(int argc, char **argv) {
    int size = argc > 1 ? atoi(argv[1]) : 1024, ch = argc > 2 ? atoi(argv[2]) : 32,
        layers = argc > 3 ? atoi(argv[3]) : 8, runs = argc > 4 ? atoi(argv[4]) : 10;
    double gflops = 2.0 * 9.0 * (double)size * size *
                    (3.0 * ch + (layers - 2) * (double)ch * ch + ch * 3.0) / 1e9;
    Model m = build(size, ch, layers);
    printf("ncnn convstack: %dx%d, %d ch, %d conv layers, %.1f GFLOP/run, %d runs\n", size, size,
           ch, layers, gflops, runs);
    int gpus = ncnn::get_gpu_count();
    if (gpus > 0) {
        const auto &gi = ncnn::get_gpu_info(0);
        printf("vulkan device: %s, fp16 packed %d storage %d arithmetic %d\n", gi.device_name(),
               gi.support_fp16_packed(), gi.support_fp16_storage(), gi.support_fp16_arithmetic());
    }
    printf("gpu mem baseline: %ld MiB\n", amdgpu_mem_mib());
    printf("%-16s %9s %11s %11s %9s %11s %10s\n", "backend", "load ms", "first ms", "median ms",
           "GFLOP/s", "max |diff|", "gpu MiB");
    std::vector<float> ref;
    struct Cfg { const char *name; bool vk, fp16; };
    for (Cfg c : {Cfg{"ncnn-cpu-fp32", false, false}, Cfg{"ncnn-vk-fp32", true, false},
                  Cfg{"ncnn-vk-fp16", true, true}}) {
        if (c.vk && gpus == 0) continue;
        Result r;
        if (!run(m, size, c.vk, c.fp16, runs, r)) {
            printf("%-16s failed\n", c.name);
            continue;
        }
        char diff[32] = "ref";
        if (ref.empty()) ref = r.out;
        else {
            float d = 0;
            for (size_t i = 0; i < ref.size(); i++) d = std::max(d, std::fabs(ref[i] - r.out[i]));
            snprintf(diff, sizeof diff, "%.2e", d);
        }
        printf("%-16s %9.1f %11.1f %11.1f %9.1f %11s %10ld\n", c.name, r.load, r.first, r.median,
               gflops / (r.median / 1e3), diff, r.mem);
        printf("%-16s gpu mem after unload: %ld MiB\n", "", amdgpu_mem_mib());
    }
    ncnn::destroy_gpu_instance();
    return 0;
}
