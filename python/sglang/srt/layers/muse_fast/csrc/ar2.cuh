




namespace mf {

struct Ar2 {
  uint8_t* mc;
  const int* ph;
  uint32_t half;
  int rank;
};

DEV uint32_t ar2_mark(uint32_t w) {
  if ((w & 0xffffu) == 0) w |= 0x8000u;
  if ((w >> 16) == 0) w |= 0x80000000u;
  return w;
}


DEV uint8_t* ar2_addr(const Ar2& a, int ph, int M, int t, int j) {
  return a.mc + (size_t)ph * a.half + (((size_t)a.rank * M + t) * 4096 + j) * 2;
}

DEV void ar2_st8(const Ar2& a, int ph, int M, int t, int j, uint2 v) {
  asm volatile("multimem.st.relaxed.sys.global.v2.f32 [%0], {%1, %2};" ::"l"(ar2_addr(a, ph, M, t, j)),
               "r"(ar2_mark(v.x)), "r"(ar2_mark(v.y))
               : "memory");
}

DEV void ar2_st16(const Ar2& a, int ph, int M, int t, int j, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(ar2_addr(a, ph, M, t, j)),
               "r"(ar2_mark(v.x)), "r"(ar2_mark(v.y)), "r"(ar2_mark(v.z)), "r"(ar2_mark(v.w))
               : "memory");
}

}
