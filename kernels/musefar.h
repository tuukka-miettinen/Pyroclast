// Attention of a pass in a layer that sees the whole chat.
// Included by muse.cpp once per kind of keys and values (KIND, see kvq.h): KERNEL_OF opens the kernel. As a function that all kinds share,
// the f16 kernels would compile to other instructions than they always had.
KERNEL_OF(32 * PA, a_long, AttnArgs) {
    constexpr int KV = KIND;
    LDS f32x8 ex[PA][PA][32];
    const int fours = (a.T + PA - 1) / PA, far = far_units(a) * 4 * fours, i = gid() - far;
    if (i < 0) four_tokens<true, KV>(a, gid() / fours, gid() % fours, ex);
    else one_token<PA, true, KV>(a, i / a.T, i % a.T, *(f32(*)[2][PA][32][8])(void*)ex);
}
