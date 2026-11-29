#pragma once
#include <cstdint>
namespace sglang {
template <typename Fn>
inline void for_each_page_copy_run(const int64_t* dst_indices, int64_t num_pages, int64_t page_size, Fn&& fn) {
int64_t run_begin = 0;
for (int64_t page = 1; page <= num_pages; ++page) {
if (page < num_pages && dst_indices[page * page_size] == dst_indices[(page - 1) * page_size] + page_size) {
continue;
}
fn(run_begin, dst_indices[run_begin * page_size], page - run_begin);
run_begin = page;
}
}
}
