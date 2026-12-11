
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

std::vector<float> loadBinary(const std::string& filename)
{
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("Cannot open " + filename);

    const auto bytes = file.tellg();
    if (bytes < 0 || bytes % sizeof(float) != 0)
        throw std::runtime_error("Invalid float file: " + filename);

    std::vector<float> data(
        static_cast<size_t>(bytes) / sizeof(float));

    file.seekg(0);
    file.read(reinterpret_cast<char*>(data.data()), bytes);

    if (!file)
        throw std::runtime_error("Read failed: " + filename);

    return data;
}

void saveBinary(const std::string& filename,
                const std::vector<float>& data)
{
    std::ofstream file(filename, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()),
               data.size() * sizeof(float));
    if (!file)
        throw std::runtime_error("Write failed: " + filename);
}

void check(cl_int status, const char* operation)
{
    if (status != CL_SUCCESS)
        throw std::runtime_error(
            std::string(operation) + " failed: " +
            std::to_string(status));
}

int main()
{
    try
    {
        constexpr size_t INPUT_SIZE = 3 * 32 * 32;
        constexpr size_t WEIGHT_SIZE = 32 * 3 * 3 * 3;
        constexpr size_t BIAS_SIZE = 32;
        constexpr size_t OUTPUT_SIZE = 32 * 32 * 32;

        auto input = loadBinary("input.bin");
        auto weights = loadBinary("onnx_weights/conv1.weight.bin");
        auto bias = loadBinary("onnx_weights/conv1.bias.bin");
        auto reference = loadBinary("conv1_reference.bin");

        if (input.size() != INPUT_SIZE ||
            weights.size() != WEIGHT_SIZE ||
            bias.size() != BIAS_SIZE ||
            reference.size() != OUTPUT_SIZE)
            throw std::runtime_error("Unexpected tensor size");

        cl_int status = CL_SUCCESS;

        cl_uint platformCount = 0;
        check(clGetPlatformIDs(0, nullptr, &platformCount),
              "clGetPlatformIDs");

        std::vector<cl_platform_id> platforms(platformCount);
        check(clGetPlatformIDs(platformCount, platforms.data(), nullptr),
              "clGetPlatformIDs");

        cl_device_id device = nullptr;

        for (auto platform : platforms)
        {
            char name[256] = {};
            clGetPlatformInfo(platform, CL_PLATFORM_NAME,
                              sizeof(name), name, nullptr);

            if (std::string(name).find("Gen OCL") == std::string::npos)
                continue;

            if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU,
                               1, &device, nullptr) == CL_SUCCESS)
                break;
        }

        if (!device)
            throw std::runtime_error("Intel Gen OCL GPU not found");

        char deviceName[256] = {};
        check(clGetDeviceInfo(device, CL_DEVICE_NAME,
                              sizeof(deviceName), deviceName, nullptr),
              "clGetDeviceInfo");

        std::cout << "GPU: " << deviceName << '\n';

        cl_context context = clCreateContext(
            nullptr, 1, &device, nullptr, nullptr, &status);
        check(status, "clCreateContext");

        cl_command_queue queue = clCreateCommandQueue(
            context, device, 0, &status);
        check(status, "clCreateCommandQueue");

        std::ifstream kernelFile("conv1.cl");
        if (!kernelFile)
            throw std::runtime_error("Cannot open conv1.cl");

        std::string source(
            (std::istreambuf_iterator<char>(kernelFile)),
            std::istreambuf_iterator<char>());

        const char* sourcePtr = source.c_str();
        const size_t sourceLength = source.size();

        cl_program program = clCreateProgramWithSource(
            context, 1, &sourcePtr, &sourceLength, &status);
        check(status, "clCreateProgramWithSource");

        status = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);

        if (status != CL_SUCCESS)
        {
            size_t logSize = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                  0, nullptr, &logSize);

            std::vector<char> log(logSize);
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                  logSize, log.data(), nullptr);

            std::cerr << log.data() << '\n';
            check(status, "clBuildProgram");
        }

        cl_kernel kernel = clCreateKernel(
            program, "conv1_relu", &status);
        check(status, "clCreateKernel");

        auto makeBuffer = [&](cl_mem_flags flags,
                              size_t bytes,
                              void* ptr)
        {
            cl_mem buffer = clCreateBuffer(
                context, flags, bytes, ptr, &status);
            check(status, "clCreateBuffer");
            return buffer;
        };

        cl_mem inputBuffer = makeBuffer(
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            input.size() * sizeof(float), input.data());

        cl_mem weightBuffer = makeBuffer(
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            weights.size() * sizeof(float), weights.data());

        cl_mem biasBuffer = makeBuffer(
            CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            bias.size() * sizeof(float), bias.data());

        std::vector<float> output(OUTPUT_SIZE);

        cl_mem outputBuffer = makeBuffer(
            CL_MEM_WRITE_ONLY,
            output.size() * sizeof(float), nullptr);

        check(clSetKernelArg(kernel, 0, sizeof(cl_mem), &inputBuffer),
              "clSetKernelArg input");
        check(clSetKernelArg(kernel, 1, sizeof(cl_mem), &weightBuffer),
              "clSetKernelArg weights");
        check(clSetKernelArg(kernel, 2, sizeof(cl_mem), &biasBuffer),
              "clSetKernelArg bias");
        check(clSetKernelArg(kernel, 3, sizeof(cl_mem), &outputBuffer),
              "clSetKernelArg output");

        const size_t globalSize[] = {32, 32, 32};

        check(clEnqueueNDRangeKernel(
                  queue, kernel, 3, nullptr,
                  globalSize, nullptr, 0, nullptr, nullptr),
              "clEnqueueNDRangeKernel");

        check(clEnqueueReadBuffer(
                  queue, outputBuffer, CL_TRUE, 0,
                  output.size() * sizeof(float),
                  output.data(), 0, nullptr, nullptr),
              "clEnqueueReadBuffer");

        saveBinary("conv1_opencl_output.bin", output);

        float maxError = 0.0f;
        double sumSquaredError = 0.0;
        size_t mismatchCount = 0;

        for (size_t i = 0; i < output.size(); ++i)
        {
            const float error = std::fabs(output[i] - reference[i]);
            maxError = std::max(maxError, error);
            sumSquaredError += double(error) * error;

            if (error > 1e-4f)
                ++mismatchCount;
        }

        const double rmse = std::sqrt(
            sumSquaredError / output.size());

        std::cout << "Output elements: " << output.size() << '\n';
        std::cout << "Maximum absolute error: " << maxError << '\n';
        std::cout << "RMSE: " << rmse << '\n';
        std::cout << "Elements with error > 1e-4: "
                  << mismatchCount << '\n';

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
    catch (const std::exception& e)
    {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}

