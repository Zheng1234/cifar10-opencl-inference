
__kernel void maxpool2x2(
    __global const float* input,
    __global float* output)
{
    const int x  = get_global_id(0);
    const int y  = get_global_id(1);
    const int ch = get_global_id(2);

    if (x >= 8 || y >= 8 || ch >= 64)
        return;

    const int input_base = ch * 16 * 16;
    const int output_base = ch * 8 * 8;

    const int ix = x * 2;
    const int iy = y * 2;

    float a = input[input_base + iy * 16 + ix];
    float b = input[input_base + iy * 16 + ix + 1];
    float c = input[input_base + (iy + 1) * 16 + ix];
    float d = input[input_base + (iy + 1) * 16 + ix + 1];

    output[output_base + y * 8 + x] =
        fmax(fmax(a, b), fmax(c, d));
}
