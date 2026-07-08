/**
 * @file   sta_back_cuda.cpp
 * @author Yi Guo 
 * @date   Feb 2026
 * @brief  Compute timing backward propagation.
 */


#include <cfloat>
#include <stdio.h>
#include "assert.h"
#include "cuda_runtime.h"
#include "utility/src/utils.cuh"

DREAMPLACE_BEGIN_NAMESPACE


template <typename T>
__global__ void computeRequiredTimebyLevel(
    const int *flat_levelized_vertices,
    const int *flat_vertex2succ,
    const int *flat_vertex2succ_start,
    const T *vertex_logic_delays,
    const T *vertex_net_delays,
    T *rat_vertices,
    const T constraint,
    const int SUPER_SINK,
    const int level_id,
    const int num_vertices_level
    )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < num_vertices_level)
    {
        int u_vertex_id = flat_levelized_vertices[i];

        /// required time from successors
        int succ_start = flat_vertex2succ_start[u_vertex_id];
        int succ_end = flat_vertex2succ_start[u_vertex_id+1];
        for (int j=succ_start; j<succ_end; j++)
        {
            int v_vertex_id = flat_vertex2succ[j];

            if (v_vertex_id == SUPER_SINK)
            {
                continue;
            }
            
            T remainingRequiredTime = rat_vertices[v_vertex_id] - vertex_net_delays[v_vertex_id] - vertex_logic_delays[u_vertex_id];
            rat_vertices[u_vertex_id] = DREAMPLACE_STD_NAMESPACE::min(rat_vertices[u_vertex_id], remainingRequiredTime);
        }
    }
}

template <typename T>
int STABackwardCudaLauncher(
    const int *flat_levelized_vertices, const int *flat_levelized_vertices_start,
    const int *flat_vertex2succ, const int *flat_vertex2succ_start, const T *vertex_logic_delays, 
    T *vertex_net_delays, T *rat_vertices, const T constraint, int num_vertices, int max_level, int SUPER_SINK)
{
    int thread_count = 64;
    int *flat_levelized_vertices_start_h = nullptr;
    cudaMallocHost((void**)&flat_levelized_vertices_start_h, sizeof(int) * (max_level + 2));
    cudaMemcpy(flat_levelized_vertices_start_h, flat_levelized_vertices_start, sizeof(int) * (max_level + 2), cudaMemcpyDeviceToHost);
    
    for (int reverse_level = max_level - 2; reverse_level >=1 ; reverse_level--)
    {
        int num_vertices_level = flat_levelized_vertices_start_h[reverse_level + 1] - flat_levelized_vertices_start_h[reverse_level];
        int block_count = ceilDiv((num_vertices_level + thread_count - 1), thread_count);

        computeRequiredTimebyLevel<<<block_count, thread_count>>>(
            flat_levelized_vertices + flat_levelized_vertices_start_h[reverse_level],
            flat_vertex2succ, flat_vertex2succ_start, 
            vertex_logic_delays, vertex_net_delays, rat_vertices,
            constraint, SUPER_SINK, reverse_level, num_vertices_level);

        cudaDeviceSynchronize();
    } 
    cudaFreeHost(flat_levelized_vertices_start_h);
    return 0;

}

#define REGISTER_KERNEL_LAUNCHER(T)                                                   \
    template int STABackwardCudaLauncher<T>(                                          \
        const int *flat_levelized_vertices, const int *flat_levelized_vertices_start, \
        const int *flat_vertex2succ, const int *flat_vertex2succ_start,               \
        const T *vertex_logic_delays, T *vertex_net_delays,                           \
        T *rat_vertices, const T constraint, int num_vertices,        \
        int max_level, int SUPER_SINK);

REGISTER_KERNEL_LAUNCHER(float);
REGISTER_KERNEL_LAUNCHER(double);

DREAMPLACE_END_NAMESPACE