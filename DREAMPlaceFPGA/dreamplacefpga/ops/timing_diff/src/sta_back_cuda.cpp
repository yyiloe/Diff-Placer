/**
 * @file   sta_back_cuda.cpp
 * @author Yi Guo 
 * @date   Feb 2026
 * @brief  Compute timing backward propagation.
 */

#include "utility/src/torch.h"
#include "utility/src/utils.h"


DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
int STABackwardCudaLauncher(
        const int *flat_levelized_vertices, const int *flat_levelized_vertices_start,
        const int *flat_vertex2succ, const int *flat_vertex2succ_start, const T *vertex_logic_delays, 
        T *vertex_net_delays, T *rat_vertices, const T constraint, int num_vertices, int max_level, const int SUPER_SINK);

#define CHECK_FLAT(x) AT_ASSERTM(x.is_cuda() && x.ndimension() == 1, #x "must be a flat tensor on GPU")
#define CHECK_EVEN(x) AT_ASSERTM((x.numel() & 1) == 0, #x "must have even number of elements")
#define CHECK_CONTIGUOUS(x) AT_ASSERTM(x.is_contiguous(), #x "must be contiguous")

at::Tensor sta_backward(
    at::Tensor flat_levelized_vertices,
    at::Tensor flat_levelized_vertices_start,
    at::Tensor flat_vertex2succ,
    at::Tensor flat_vertex2succ_start,
    at::Tensor vertex_net_delays,
    at::Tensor vertex_logic_delays,
    at::Tensor at_vertices,
    double constraint,
    int num_vertices,
    int SUPER_SINK){

    CHECK_FLAT(flat_levelized_vertices);
    CHECK_CONTIGUOUS(flat_levelized_vertices);
    CHECK_FLAT(flat_levelized_vertices_start);
    CHECK_CONTIGUOUS(flat_levelized_vertices_start);
    CHECK_FLAT(flat_vertex2succ);
    CHECK_CONTIGUOUS(flat_vertex2succ);
    CHECK_FLAT(flat_vertex2succ_start);
    CHECK_CONTIGUOUS(flat_vertex2succ_start);
    CHECK_FLAT(vertex_logic_delays);
    CHECK_CONTIGUOUS(vertex_logic_delays);
    CHECK_FLAT(vertex_net_delays);
    CHECK_CONTIGUOUS(vertex_net_delays);
    CHECK_FLAT(at_vertices);
    CHECK_CONTIGUOUS(at_vertices);

    int max_level = flat_levelized_vertices_start.numel() - 2;
    at::Tensor rat_vertices = at::ones(num_vertices, at_vertices.options()) * constraint; // the last element is the super sink vertex

    DREAMPLACE_DISPATCH_FLOATING_TYPES(at_vertices, "STABackwardCudaLauncher", [&] {
        STABackwardCudaLauncher<scalar_t>(
            DREAMPLACE_TENSOR_DATA_PTR(flat_levelized_vertices, int),
            DREAMPLACE_TENSOR_DATA_PTR(flat_levelized_vertices_start, int),
            DREAMPLACE_TENSOR_DATA_PTR(flat_vertex2succ, int),
            DREAMPLACE_TENSOR_DATA_PTR(flat_vertex2succ_start, int),
            DREAMPLACE_TENSOR_DATA_PTR(vertex_logic_delays, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(vertex_net_delays, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(rat_vertices, scalar_t),
            constraint, num_vertices, max_level, SUPER_SINK);
    });

    return rat_vertices;

    }

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("sta_backward", &DREAMPLACE_NAMESPACE::sta_backward, "Timing forward (CUDA)");
}