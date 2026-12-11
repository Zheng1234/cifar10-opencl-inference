
__kernel void conv1_relu(
    __global const float* input,
    __global const float* weights,
    __global const float* bias,
    __global float* output)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int oc = get_global_id(2);

    if (x >= 32 || y >= 32 || oc >= 32)
        return;

    float sum = bias[oc];

    for (int ic = 0; ic < 3; ++ic)
    {
        for (int ky = 0; ky < 3; ++ky)
        {
            for (int kx = 0; kx < 3; ++kx)
            {
                const int ix = x + kx - 1;
                const int iy = y + ky - 1;

                if (ix >= 0 && ix < 32 &&
                    iy >= 0 && iy < 32)
                {
                    const int input_index =
                        ic * 32 * 32 + iy * 32 + ix;

                    const int weight_index =
                        oc * 3 * 3 * 3 +
                        ic * 3 * 3 +
                        ky * 3 + kx;

                    sum += input[input_index] *
                           weights[weight_index];
                }
            }
        }
    }

    // ReLU activation.
    output[oc * 32 * 32 + y * 32 + x] =
        fmax(sum, 0.0f);
}

