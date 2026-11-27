#include <torch/extension.h>
torch::Tensor okc_prepare_maps(torch::Tensor codeA, torch::Tensor groupedA,
                               torch::Tensor codeB, torch::Tensor groupedB);
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch,
             torch::Tensor maps, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
