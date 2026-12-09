#ifndef _cpu_sa_h
#define _cpu_sa_h

#include <cstdint>
#include <cstddef>
#include <vector>

#ifdef _MSC_VER
    
    typedef __int64 int64_t;
    typedef unsigned __int64 uint64_t;

    
    
#if _MSC_VER < 1900
#define thread_local __declspec(thread)
#endif
#endif

enum Proposal {
    Gibbs,       
    Metropolis,  
};
enum VariableOrder {
    Sequential,
    Random,
};

double get_flip_energy(
    int var, std::int8_t* state, const std::vector<double>& h,
    const std::vector<std::vector<int>>& neighbors,
    const std::vector<std::vector<double>>& neighbour_couplings
);

void simulated_annealing_run(
    std::int8_t* state, const std::vector<double>& h,
    const std::vector<std::vector<int>>& neighbors,
    const std::vector<std::vector<double>>& neighbour_couplings,
    const int sweeps_per_beta,
    const std::vector<double>& beta_schedule
);

typedef bool (*const callback)(void* const function);

int general_simulated_annealing(
    std::int8_t* states,
    double* energies,
    const int num_samples,
    const std::vector<double> h,
    const std::vector<int> coupler_starts,
    const std::vector<int> coupler_ends,
    const std::vector<double> coupler_values,
    const int sweeps_per_beta,
    const std::vector<double> beta_schedule,
    const uint64_t seed,
    const VariableOrder varorder,
    const Proposal proposal_acceptance_criteria,
    callback interrupt_callback,
    void* const interrupt_function,
    const int num_threads = 0
);


int dense_simulated_annealing(
    std::int8_t* states, double* energies, int num_samples,
    const double* matrix, int matrix_size, int sweeps_per_beta,
    const std::vector<double>& beta_schedule, uint64_t seed, int num_threads,
    bool adaptive, std::size_t cache_budget,
    std::vector<std::size_t>& cache_stats
);

#endif
