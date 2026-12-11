__kernel void fc1_relu(
    __global const float* input,
    __global const float* weights,
    __global const float* bias,
    __global float* output)
{
    const int out = get_global_id(0);

    if (out >= 128)
        return;

    float sum = bias[out];

    for (int i = 0; i < 4096; ++i)
    {
        sum += input[i] * weights[out * 4096 + i];
    }

    output[out] = fmax(sum, 0.0f);
}