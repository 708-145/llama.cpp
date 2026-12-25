#include "ggml-iq3-cxs2.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

namespace {

struct bench_options {
    size_t n_neurons = 4096;
    size_t n_embd = 4160;
    size_t n_iters = 100;
    std::vector<int> threads = {1, 4, 8, 10, 12, 16, 24};
    std::vector<float> fractions = {0.01f, 0.05f, 0.10f, 0.20f, 0.50f, 1.00f};
};

bool parse_size(const char * value, size_t & result) {
    char * end = nullptr;
    unsigned long long parsed = std::strtoull(value, &end, 10);
    if (!value[0] || *end != '\0') {
        return false;
    }
    result = static_cast<size_t>(parsed);
    return result > 0;
}

bool parse_int_list(const char * value, std::vector<int> & result) {
    result.clear();
    std::string text(value);
    while (!text.empty()) {
        const size_t comma = text.find(',');
        const std::string item = text.substr(0, comma);
        char * end = nullptr;
        long parsed = std::strtol(item.c_str(), &end, 10);
        if (*end != '\0' || parsed < 1) {
            return false;
        }
        result.push_back(static_cast<int>(parsed));
        if (comma == std::string::npos) {
            break;
        }
        text.erase(0, comma + 1);
    }
    return !result.empty();
}

bool parse_fraction_list(const char * value, std::vector<float> & result) {
    result.clear();
    std::string text(value);
    while (!text.empty()) {
        const size_t comma = text.find(',');
        const std::string item = text.substr(0, comma);
        char * end = nullptr;
        float parsed = std::strtof(item.c_str(), &end);
        if (*end != '\0' || parsed <= 0.0f || parsed > 100.0f) {
            return false;
        }
        result.push_back(parsed / 100.0f);
        if (comma == std::string::npos) {
            break;
        }
        text.erase(0, comma + 1);
    }
    return !result.empty();
}

void usage(const char * argv0) {
    std::fprintf(stderr,
        "Usage: %s [--neurons N] [--embd N] [--iterations N]\n"
        "          [--threads 1,4,8] [--active 1,5,10,20,50,100]\n",
        argv0);
}

bool parse_args(int argc, char ** argv, bench_options & options) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--neurons") == 0 && i + 1 < argc) {
            if (!parse_size(argv[++i], options.n_neurons)) {
                return false;
            }
        } else if (std::strcmp(argv[i], "--embd") == 0 && i + 1 < argc) {
            if (!parse_size(argv[++i], options.n_embd)) {
                return false;
            }
        } else if (std::strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
            if (!parse_size(argv[++i], options.n_iters)) {
                return false;
            }
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            if (!parse_int_list(argv[++i], options.threads)) {
                return false;
            }
        } else if (std::strcmp(argv[i], "--active") == 0 && i + 1 < argc) {
            if (!parse_fraction_list(argv[++i], options.fractions)) {
                return false;
            }
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return false;
        } else {
            usage(argv[0]);
            return false;
        }
    }
    return true;
}

bool cpu_has_avx2() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#elif defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

double now_ns() {
    return std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void run_worker(
        int first_thread,
        int thread_count,
        const std::vector<dna_iq3_cxs2_active_neuron> & active,
        size_t active_count,
        const std::vector<dna_iq3_cxs2_block> & blocks,
        size_t n_lines,
        const std::vector<uint8_t> & scales,
        bool avx2,
        double & sink) {
    const size_t first = static_cast<size_t>(first_thread);
    const size_t nth = static_cast<size_t>(thread_count);
    const size_t tiles_per_thread = (n_lines + nth - 1) / nth;
    const size_t tile0 = first * tiles_per_thread;
    const size_t tile1 = std::min(tile0 + tiles_per_thread, n_lines);

    float accum[DNA_IQ3_CXS2_WEIGHTS_PER_LINE];
    double local_sink = 0.0;
    for (size_t tile = tile0; tile < tile1; ++tile) {
        std::fill(std::begin(accum), std::end(accum), 0.0f);
        if (avx2) {
            dna_iq3_cxs2_down_tile_accum_avx2(
                accum, active.data(), active_count, tile, n_lines,
                blocks.data(), scales.data(), 10);
        } else {
            dna_iq3_cxs2_down_tile_accum(
                accum, active.data(), active_count, tile, n_lines,
                blocks.data(), scales.data(), 10);
        }
        for (float value : accum) {
            local_sink += value;
        }
    }
    sink = local_sink;
}

double run_bench(
        int thread_count,
        bool avx2,
        size_t n_iters,
        size_t n_lines,
        const std::vector<dna_iq3_cxs2_active_neuron> & active,
        size_t active_count,
        const std::vector<dna_iq3_cxs2_block> & blocks,
        const std::vector<uint8_t> & scales) {
    std::vector<std::thread> workers;
    std::vector<double> sinks(thread_count, 0.0);
    const double start = now_ns();

    for (size_t iter = 0; iter < n_iters; ++iter) {
        workers.clear();
        for (int thread = 0; thread < thread_count; ++thread) {
            workers.emplace_back(
                run_worker, thread, thread_count, std::cref(active),
                active_count, std::cref(blocks), n_lines,
                std::cref(scales), avx2, std::ref(sinks[thread]));
        }
        for (std::thread & worker : workers) {
            worker.join();
        }
    }

    return (now_ns() - start) / static_cast<double>(n_iters);
}

} // namespace

int main(int argc, char ** argv) {
    bench_options options;
    if (argc > 1 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
        usage(argv[0]);
        return 0;
    }
    if (!parse_args(argc, argv, options)) {
        return 2;
    }

    if (options.n_embd % DNA_IQ3_CXS2_WEIGHTS_PER_LINE != 0) {
        std::fprintf(stderr,
            "error: --embd must be a multiple of %d\n",
            DNA_IQ3_CXS2_WEIGHTS_PER_LINE);
        return 2;
    }

    const size_t n_lines = options.n_embd / DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
    std::vector<dna_iq3_cxs2_block> blocks(options.n_neurons * n_lines);
    std::vector<uint8_t> scales(options.n_neurons * 8);
    std::vector<dna_iq3_cxs2_active_neuron> active(options.n_neurons);
    std::vector<float> row(options.n_embd);

    for (size_t neuron = 0; neuron < options.n_neurons; ++neuron) {
        active[neuron].index = static_cast<int32_t>(neuron);
        active[neuron].activation = 0.5f;
        for (size_t weight = 0; weight < options.n_embd; ++weight) {
            row[weight] = 0.1f * sinf(
                static_cast<float>((neuron * 13 + weight * 7) * 0.071));
        }
        dna_iq3_cxs2_quantize_row(
            row.data(), options.n_embd,
            blocks.data() + neuron * n_lines,
            scales.data() + neuron * 8);
    }

    const bool avx2 = cpu_has_avx2();
    std::printf(
        "isolated down projection: N_NEURONS=%zu N_EMBD=%zu N_ITERS=%zu "
        "AVX2=%s\n",
        options.n_neurons, options.n_embd, options.n_iters,
        avx2 ? "yes" : "no");
    std::printf(
        "active%% threads  scalar_ns  avx2_ns  avx2/scalar avx2_Gweights/s "
        "scalar_Gweights/s\n");

    for (float fraction : options.fractions) {
        size_t active_count =
            static_cast<size_t>(fraction * options.n_neurons + 0.5f);
        active_count = std::clamp(active_count, size_t{1}, options.n_neurons);

        for (int thread_count : options.threads) {
            double scalar_ns = run_bench(
                thread_count, false, options.n_iters, n_lines,
                active, active_count, blocks, scales);
            double avx2_ns = avx2
                ? run_bench(thread_count, true, options.n_iters, n_lines,
                           active, active_count, blocks, scales)
                : scalar_ns;

            const double weights = static_cast<double>(active_count * options.n_embd);
            const double avx2_speedup = avx2_ns > 0.0 ? scalar_ns / avx2_ns : 1.0;
            const double avx2_gweights = weights / avx2_ns;
            const double scalar_gweights = weights / scalar_ns;

            std::printf(
                "%5.0f%% %7d %10.0f %9.0f %12.3f %16.3f %18.3f\n",
                fraction * 100.0f, thread_count, scalar_ns, avx2_ns,
                avx2_speedup, avx2_gweights, scalar_gweights);
        }
    }

    return 0;
}
