#include <CL/cl.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>
#include <cstdlib>

constexpr size_t INPUT_SIZE = 128;
constexpr size_t OUTPUT_SIZE = 10;

const char* classNames[] = {
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
};

std::vector<float> loadBinary(const char* filename, size_t count)
{
    std::vector<float> data(count);
    std::ifstream file(filename, std::ios::binary);

    if (!file)
    {
        std::cerr << "Cannot open " << filename << '\n';
        std::exit(1);
    }

    file.read(reinterpret_cast<char*>(data.data()),
              count * sizeof(float));

    if (!file || file.gcount() !=
        static_cast<std::streamsize>(count * sizeof(float)))
    {
        std::cerr << "Invalid data size in " << filename << '\n';
        std::exit(1);
    }

    return data;
}

int main()
{
    auto input = loadBinary("fc1_opencl_output.bin", INPUT_SIZE);
    auto weights = loadBinary("onnx_weights/fc2.weight.bin",
                              OUTPUT_SIZE * INPUT_SIZE);
    auto bias = loadBinary("onnx_weights/fc2.bias.bin", OUTPUT_SIZE);
    auto reference = loadBinary("fc2_reference.bin", OUTPUT_SIZE);

    std::vector<float> output(OUTPUT_SIZE);

    cl_int err;
    cl_uint numPlatforms = 0;

    err = clGetPlatformIDs(0, nullptr, &numPlatforms);
    if (err != CL_SUCCESS || numPlatforms == 0)
    {
        std::cerr << "No OpenCL platforms found\n";
        return 1;
    }

    std::vector<cl_platform_id> platforms(numPlatforms);
    clGetPlatformIDs(numPlatforms, platforms.data(), nullptr);

    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;

    for (auto p : platforms)
    {
        char platformName[256] = {};
        clGetPlatformInfo(p, CL_PLATFORM_NAME, sizeof(platformName),
                          platformName, nullptr);

        if (std::string(platformName).find("Gen OCL") != std::string::npos)
        {
            platform = p;
            break;
        }
    }

    if (!platform)
    {
        std::cerr << "Intel Gen OCL platform not found\n";
        return 1;
    }

    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
    if (err != CL_SUCCESS)
    {
        std::cerr << "GPU device not found\n";
        return 1;
    }

    char deviceName[256] = {};
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(deviceName),
                    deviceName, nullptr);
    std::cout << "GPU: " << deviceName << '\n';

    cl_context context = clCreateContext(nullptr, 1, &device,
                                         nullptr, nullptr, &err);
    if (!context || err != CL_SUCCESS)
    {
        std::cerr << "Context creation failed: " << err << '\n';
        return 1;
    }

    cl_command_queue queue =
        clCreateCommandQueue(context, device, 0, &err);

    if (!queue || err != CL_SUCCESS)
    {
        std::cerr << "Command queue creation failed: " << err << '\n';
        return 1;
    }

    std::ifstream kernelFile("fc2.cl");
    if (!kernelFile)
    {
        std::cerr << "Cannot open fc2.cl\n";
        return 1;
    }

    std::string source((std::istreambuf_iterator<char>(kernelFile)),
                       std::istreambuf_iterator<char>());

    const char* sourcePtr = source.c_str();
    size_t sourceSize = source.size();

    cl_program program = clCreateProgramWithSource(
        context, 1, &sourcePtr, &sourceSize, &err);

    if (!program || err != CL_SUCCESS)
    {
        std::cerr << "Program creation failed: " << err << '\n';
        return 1;
    }

    err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
    if (err != CL_SUCCESS)
    {
        char buildLog[8192] = {};
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                              sizeof(buildLog), buildLog, nullptr);
        std::cerr << "Kernel build failed:\n" << buildLog << '\n';
        return 1;
    }

    cl_kernel kernel = clCreateKernel(program, "fc2", &err);
    if (!kernel || err != CL_SUCCESS)
    {
        std::cerr << "Kernel creation failed: " << err << '\n';
        return 1;
    }

    cl_mem inputBuffer = clCreateBuffer(
        context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        INPUT_SIZE * sizeof(float), input.data(), &err);

    cl_mem weightBuffer = clCreateBuffer(
        context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        weights.size() * sizeof(float), weights.data(), &err);

    cl_mem biasBuffer = clCreateBuffer(
        context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        OUTPUT_SIZE * sizeof(float), bias.data(), &err);

    cl_mem outputBuffer = clCreateBuffer(
        context, CL_MEM_WRITE_ONLY,
        OUTPUT_SIZE * sizeof(float), nullptr, &err);

    if (!inputBuffer || !weightBuffer || !biasBuffer || !outputBuffer)
    {
        std::cerr << "OpenCL buffer allocation failed: " << err << '\n';
        return 1;
    }

    clSetKernelArg(kernel, 0, sizeof(cl_mem), &inputBuffer);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &weightBuffer);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &biasBuffer);
    clSetKernelArg(kernel, 3, sizeof(cl_mem), &outputBuffer);

    size_t globalSize = OUTPUT_SIZE;

    err = clEnqueueNDRangeKernel(queue, kernel, 1, nullptr,
                                 &globalSize, nullptr, 0, nullptr, nullptr);

    if (err != CL_SUCCESS)
    {
        std::cerr << "Kernel execution failed: " << err << '\n';
        return 1;
    }

    clFinish(queue);

    err = clEnqueueReadBuffer(queue, outputBuffer, CL_TRUE, 0,
                              OUTPUT_SIZE * sizeof(float),
                              output.data(), 0, nullptr, nullptr);

    if (err != CL_SUCCESS)
    {
        std::cerr << "Output read failed: " << err << '\n';
        return 1;
    }

    float maxError = 0.0f;
    double squaredError = 0.0;
    size_t mismatchCount = 0;

    for (size_t i = 0; i < OUTPUT_SIZE; ++i)
    {
        float error = std::abs(output[i] - reference[i]);
        maxError = std::max(maxError, error);
        squaredError += static_cast<double>(error) * error;

        if (error > 1e-4f)
            ++mismatchCount;
    }

    double rmse = std::sqrt(squaredError / OUTPUT_SIZE);

    std::ofstream outputFile("fc2_opencl_output.bin", std::ios::binary);
    outputFile.write(reinterpret_cast<const char*>(output.data()),
                     OUTPUT_SIZE * sizeof(float));

    const size_t predicted =
        std::distance(output.begin(),
                      std::max_element(output.begin(), output.end()));

    const size_t referencePredicted =
        std::distance(reference.begin(),
                      std::max_element(reference.begin(), reference.end()));

    std::cout << "\n========== FC2 Results ==========\n";
    std::cout << "Output elements: " << OUTPUT_SIZE << '\n';
    std::cout << "Maximum absolute error: " << maxError << '\n';
    std::cout << "RMSE: " << rmse << '\n';
    std::cout << "Elements with error > 1e-4: "
              << mismatchCount << '\n';

    std::cout << "\nGPU prediction: " << classNames[predicted]
              << " (class " << predicted << ")\n";

    std::cout << "PyTorch prediction: "
              << classNames[referencePredicted]
              << " (class " << referencePredicted << ")\n";

    std::cout << "\nClass logits:\n";

    for (size_t i = 0; i < OUTPUT_SIZE; ++i)
    {
        std::cout << classNames[i]
                  << ": GPU=" << output[i]
                  << ", PyTorch=" << reference[i] << '\n';
    }

    clReleaseMemObject(inputBuffer);
    clReleaseMemObject(weightBuffer);
    clReleaseMemObject(biasBuffer);
    clReleaseMemObject(outputBuffer);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}