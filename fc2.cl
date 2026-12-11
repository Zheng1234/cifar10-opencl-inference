__kernel void fc2(
    __global const float* input,
    __global const float* weights,
    __global const float* bias,
    __global float* output)
{
    const int out = get_global_id(0);

    if (out >= 10)
        return;

    float sum = bias[out];

    for (int i = 0; i < 128; ++i)
    {
        sum += input[i] * weights[out * 128 + i];
    }

    // Output raw class logits. No ReLU or softmax here.
    output[out] = sum;
}