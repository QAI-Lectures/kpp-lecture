

#include "sa.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>  



#define FASTRAND(rand, state)                                   \
    do {                                                        \
        uint64_t x = (state)[0];                                \
        uint64_t const y = (state)[1];                          \
        (state)[0] = y;                                         \
        x ^= x << 23;                                           \
        (state)[1] = x ^ y ^ (x >> 17) ^ (y >> 26);             \
        rand = (state)[1] + y;                                  \
    } while (0)


#define RANDMAX ((uint64_t)-1L)

using namespace std;


static vector<pair<int, int>> split_work(int total, int nthreads) {
    vector<pair<int, int>> ranges;
    if (nthreads <= 0) {
        nthreads = 1;
    }
    int per_thread = total / nthreads;
    int remainder = total % nthreads;
    int start = 0;
    for (int i = 0; i < nthreads; ++i) {
        int count = per_thread + (i < remainder ? 1 : 0);
        if (count > 0) {
            ranges.emplace_back(start, start + count);
            start += count;
        }
    }
    return ranges;
}


double get_flip_energy(
    int var, std::int8_t* state, const vector<double>& h,
    const vector<vector<int>>& neighbors,
    const vector<vector<double>>& neighbour_couplings
) {
    double energy = h[var];
    for (int n_i = 0; n_i < neighbors[var].size(); n_i++) {
        energy += state[neighbors[var][n_i]] * neighbour_couplings[var][n_i];
    }
    return -2 * state[var] * energy;
}



template <VariableOrder varorder, Proposal proposal_acceptance_criteria,
    typename InitialEnergy, typename UpdateEnergy>
void annealing_run(
    std::int8_t* state, int num_vars, const int sweeps_per_beta,
    const vector<double>& beta_schedule, uint64_t seed,
    InitialEnergy initial_energy, UpdateEnergy update_energy
) {
    
    double* delta_energy = (double*)malloc(num_vars * sizeof(double));

    
    uint64_t rng_state[2];
    rng_state[0] = seed ? seed : RANDMAX;
    rng_state[1] = seed ^ 0x9E3779B97F4A7C15ULL;

    uint64_t rand;
    for (int var = 0; var < num_vars; var++) {
        delta_energy[var] = initial_energy(var);
    }

    bool flip_spin;
    for (size_t beta_idx = 0; beta_idx < beta_schedule.size(); beta_idx++) {
        const double beta = beta_schedule[beta_idx];
        for (int sweep = 0; sweep < sweeps_per_beta; sweep++) {
            
            
            const double threshold = 44.36142 / beta;  
            for (int varI = 0; varI < num_vars; varI++) {
                int var;
                if constexpr (varorder == Random) {
                    FASTRAND(rand, rng_state);
                    var = static_cast<int>(rand % num_vars);
                } else {
                    var = varI;
                }
                
                if (delta_energy[var] >= threshold) {
                    continue;
                }

                flip_spin = false;

                if constexpr (proposal_acceptance_criteria == Metropolis) {
                    if (delta_energy[var] <= 0.0) {
                        flip_spin = true;  
                    } else {
                        FASTRAND(rand, rng_state);
                        
                        
                        
                        if (exp(-delta_energy[var] * beta) * RANDMAX > rand) {
                            flip_spin = true;
                        }
                    }
                } else {
                    
                    
                    
                    
                    FASTRAND(rand, rng_state);
                    if (RANDMAX > rand * (1.0 + exp(delta_energy[var] * beta))) {
                        flip_spin = true;
                    }
                }

                if (flip_spin) {
                    
                    const std::int8_t multiplier = 4 * state[var];
                    
                    update_energy(var, multiplier, delta_energy);
                    state[var] *= -1;         
                    delta_energy[var] *= -1;  
                }
            }
        }
    }

    free(delta_energy);
}


template <VariableOrder varorder, Proposal proposal_acceptance_criteria>
void simulated_annealing_run(
    std::int8_t* state, const vector<double>& h,
    const vector<vector<int>>& neighbors,
    const vector<vector<double>>& neighbour_couplings,
    int sweeps_per_beta, const vector<double>& beta_schedule, uint64_t seed
) {
    annealing_run<varorder, proposal_acceptance_criteria>(
        state, static_cast<int>(h.size()), sweeps_per_beta, beta_schedule, seed,
        [&](int var) {
            return get_flip_energy(var, state, h, neighbors, neighbour_couplings);
        },
        [&](int var, int multiplier, double* delta_energy) {
            for (size_t k = 0; k < neighbors[var].size(); ++k) {
                int neighbor = neighbors[var][k];
                delta_energy[neighbor] +=
                    multiplier * neighbour_couplings[var][k] * state[neighbor];
            }
        });
}


struct CachedAnnealingRow {
    vector<int> neighbors;
    vector<double> weights;
    bool ready = false;
    int degree = 0;
    int visits = 0;
};


int dense_simulated_annealing(
    std::int8_t* states, double* energies, int num_samples,
    const double* matrix, int matrix_size, int sweeps_per_beta,
    const vector<double>& beta_schedule, uint64_t seed, int num_threads,
    bool adaptive, size_t cache_budget, vector<size_t>& cache_stats
) {
    const int n = matrix_size - 1;
    
    auto coupling = [&](int i, int j) {
        int row = i > j ? i : j;
        int col = i > j ? j : i;
        double lower = matrix[static_cast<size_t>(row) * matrix_size + col];
        return lower + matrix[static_cast<size_t>(col) * matrix_size + row];
    };
    auto field = [&](int i) {
        return matrix[static_cast<size_t>(i) * matrix_size + n] +
            matrix[static_cast<size_t>(n) * matrix_size + i];
    };
    int threads = num_threads;
    if (threads <= 0) {
        threads = static_cast<int>(thread::hardware_concurrency());
    }
    if (threads <= 0) {
        threads = 1;
    }
    if (threads > num_samples) {
        threads = num_samples;
    }
    vector<thread> workers;
    atomic<size_t> cached_rows{0};
    atomic<size_t> cached_bytes{0};
    for (auto [start, end] : split_work(num_samples, threads)) {
        auto run_range = [&, start, end]() {
            
            vector<CachedAnnealingRow> rows(adaptive ? n : 0);
            size_t remaining = cache_budget / threads;
            size_t row_count = 0;
            for (int sample = start; sample < end; ++sample) {
                std::int8_t* state = states + static_cast<size_t>(sample) * n;
                annealing_run<Random, Metropolis>(
                    state, n, sweeps_per_beta, beta_schedule,
                    seed ? seed + sample : 1ULL + sample,
                    [&](int var) {
                        double energy = field(var);
                        if (adaptive && rows[var].ready) {
                            const auto& row = rows[var];
                            for (size_t k = 0; k < row.neighbors.size(); ++k) {
                                energy += state[row.neighbors[k]] * row.weights[k];
                            }
                        } else {
                            int degree = 0;
                            for (int j = 0; j < n; ++j) {
                                if (j != var) {
                                    double weight = coupling(var, j);
                                    energy += state[j] * weight;
                                    if (weight != 0.0) {
                                        ++degree;
                                    }
                                }
                            }
                            if (adaptive) {
                                rows[var].degree = degree;
                                
                                rows[var].visits = 0;
                            }
                        }
                        return -2 * state[var] * energy;
                    },
                    [&](int var, int multiplier, double* delta_energy) {
                        if (adaptive && rows[var].ready) {
                            const auto& row = rows[var];
                            for (size_t k = 0; k < row.neighbors.size(); ++k) {
                                int j = row.neighbors[k];
                                delta_energy[j] += multiplier * row.weights[k] * state[j];
                            }
                            return;
                        }
                        
                        const size_t row_bytes = adaptive ?
                            static_cast<size_t>(rows[var].degree) *
                            (sizeof(int) + sizeof(double)) : 0;
                        
                        
                        if (adaptive && rows[var].visits < 2) {
                            ++rows[var].visits;
                        }
                        bool compact = row_bytes <= static_cast<size_t>(n) * sizeof(double);
                        bool cache = adaptive && (compact || rows[var].visits == 2)
                            && row_bytes <= remaining;
                        if (cache) {
                            rows[var].neighbors.reserve(rows[var].degree);
                            rows[var].weights.reserve(rows[var].degree);
                            remaining -= row_bytes;
                        }
                        for (int j = 0; j < n; ++j) {
                            if (j != var) {
                                double weight = coupling(var, j);
                                delta_energy[j] += multiplier * weight * state[j];
                                if (cache && weight != 0.0) {
                                    rows[var].neighbors.push_back(j);
                                    rows[var].weights.push_back(weight);
                                }
                            }
                        }
                        if (cache) {
                            rows[var].ready = true;
                            ++row_count;
                        }
                    });
                
                double energy = 0.0;
                for (int i = 0; i < n; ++i) {
                    energy += state[i] * field(i);
                }
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < i; ++j) {
                        energy += state[i] * coupling(i, j) * state[j];
                    }
                }
                energies[sample] = energy;
            }
            cached_rows.fetch_add(row_count, std::memory_order_relaxed);
            cached_bytes.fetch_add(cache_budget / threads - remaining,
                std::memory_order_relaxed);
        };
        
        if (threads == 1) {
            run_range();
        } else {
            workers.emplace_back(run_range);
        }
    }
    for (auto& worker : workers) {
        worker.join();
    }
    cache_stats = {cached_rows.load(), cached_bytes.load()};
    return num_samples;
}


double get_state_energy(
    std::int8_t* state, const vector<double>& h,
    const vector<int>& coupler_starts, const vector<int>& coupler_ends,
    const vector<double>& coupler_weights
) {
    double energy = 0.0;
    for (size_t var = 0; var < h.size(); var++) {
        energy += static_cast<double>(state[var]) * h[var];
    }
    for (size_t c = 0; c < coupler_starts.size(); c++) {
        energy += static_cast<double>(state[coupler_starts[c]]) *
            coupler_weights[c] * static_cast<double>(state[coupler_ends[c]]);
    }
    return energy;
}


int general_simulated_annealing(
    std::int8_t* states, double* energies, const int num_samples,
    const vector<double> h, const vector<int> coupler_starts,
    const vector<int> coupler_ends, const vector<double> coupler_weights,
    const int sweeps_per_beta, const vector<double> beta_schedule,
    const uint64_t seed, const VariableOrder varorder,
    const Proposal proposal_acceptance_criteria, callback interrupt_callback,
    void* const interrupt_function, const int num_threads
) {
    const int num_vars = static_cast<int>(h.size());
    
    if (!((coupler_starts.size() == coupler_ends.size()) &&
                (coupler_starts.size() == coupler_weights.size()))) {
        throw runtime_error("coupler vectors have mismatched lengths");
    }

    for (size_t cplr = 0; cplr < coupler_starts.size(); cplr++) {
        int u = coupler_starts[cplr];
        int v = coupler_ends[cplr];
        if ((u < 0) || (v < 0) || (u >= num_vars) || (v >= num_vars)) {
            throw runtime_error("coupler indexes contain an invalid variable");
        }
    }

    
    vector<vector<int>> neighbors(num_vars);
    vector<vector<double>> neighbour_couplings(num_vars);

    for (size_t cplr = 0; cplr < coupler_starts.size(); cplr++) {
        int u = coupler_starts[cplr];
        int v = coupler_ends[cplr];
        double w = coupler_weights[cplr];
        neighbors[u].push_back(v);
        neighbors[v].push_back(u);
        neighbour_couplings[u].push_back(w);
        neighbour_couplings[v].push_back(w);
    }

    
    int nthreads = num_threads;
    if (nthreads <= 0) {
        nthreads = static_cast<int>(thread::hardware_concurrency());
        if (nthreads <= 0) {
            nthreads = 4;  
        }
    }
    if (nthreads > num_samples) {
        nthreads = num_samples;
    }
    if (nthreads < 1) {
        nthreads = 1;
    }

    auto ranges = split_work(num_samples, (int)nthreads);
    vector<thread> workers;
    atomic<bool> interrupted{false};  
    mutex interrupt_mutex;            

    for (auto [start, end] : ranges) {
        auto run_range = [&, start, end]() {
            for (int s = start; s < end; ++s) {
                
                if (interrupt_function && !interrupted.load()) {
                    bool should_interrupt;
                    {
                        lock_guard<mutex> lock(interrupt_mutex);
                        should_interrupt = interrupt_callback(interrupt_function);
                    }
                    if (should_interrupt) {
                        interrupted.store(true);
                        break;
                    }
                }
                if (interrupted.load()) {
                    break;
                }

                std::int8_t* state = states + s * num_vars;
                uint64_t local_seed = seed ? (seed + s) : (1ULL + s);

                
                if (varorder == Random) {
                    if (proposal_acceptance_criteria == Metropolis) {
                        simulated_annealing_run<Random, Metropolis>(
                            state, h, neighbors, neighbour_couplings, sweeps_per_beta,
                            beta_schedule, local_seed);
                    } else {
                        simulated_annealing_run<Random, Gibbs>(
                            state, h, neighbors, neighbour_couplings, sweeps_per_beta,
                            beta_schedule, local_seed);
                    }
                } else {
                    if (proposal_acceptance_criteria == Metropolis) {
                        simulated_annealing_run<Sequential, Metropolis>(
                            state, h, neighbors, neighbour_couplings, sweeps_per_beta,
                            beta_schedule, local_seed);
                    } else {
                        simulated_annealing_run<Sequential, Gibbs>(
                            state, h, neighbors, neighbour_couplings, sweeps_per_beta,
                            beta_schedule, local_seed);
                    }
                }

                energies[s] = get_state_energy(state, h, coupler_starts, coupler_ends,
                    coupler_weights);
            }
        };
        
        if (nthreads == 1) {
            run_range();
        } else {
            workers.emplace_back(run_range);
        }
    }

    for (auto& t : workers) {
        if (t.joinable()) {
            t.join();
        }
    }
    return interrupted ? 0 : num_samples;  
}
