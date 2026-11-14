#include "ops/activation.h"
#include "tensor/device.h"
#include "tensor/tensor.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <sstream>
#include <vector>

namespace py = pybind11;

using mytensor::Device;
using Tensor = mytensor::Tensor<float>;

namespace {

using FloatArray =
    py::array_t<float, py::array::c_style | py::array::forcecast>;

Tensor from_numpy(const FloatArray &arr, Device device) {
  std::vector<uint64_t> shape(arr.shape(), arr.shape() + arr.ndim());
  Tensor t(shape, Device::CPU);
  std::copy_n(arr.data(), t.numel(), t.data());
  return device == Device::GPU ? t.gpu() : t;
}

py::array_t<float> to_numpy(const Tensor &t) {
  Tensor h = t.cpu();
  const auto shape = h.shape();
  py::array_t<float> arr(std::vector<py::ssize_t>(shape.begin(), shape.end()));
  std::copy_n(h.data(), h.numel(), arr.mutable_data());
  return arr;
}

std::string repr(const Tensor &t) {
  std::ostringstream os;
  os << "Tensor(shape=[";
  const auto shape = t.shape();
  for (size_t i = 0; i < shape.size(); ++i)
    os << (i ? ", " : "") << shape[i];
  os << "], device=" << (t.device() == Device::CPU ? "CPU" : "GPU") << ")";
  return os.str();
}
} // namespace

PYBIND11_MODULE(_C, m) {
  py::enum_<Device>(m, "Device")
      .value("CPU", Device::CPU)
      .value("GPU", Device::GPU);

  py::class_<Tensor>(m, "Tensor")
      .def(py::init<const std::vector<uint64_t>, Device>(), py::arg("shape"),
           py::arg("device") = Device::CPU)
      .def_static("from_numpy", &from_numpy, py::arg("array"),
                  py::arg("device") = Device::CPU)
      .def("numpy", &to_numpy)
      .def_property_readonly("shape", &Tensor::shape)
      .def_property_readonly("device", &Tensor::device)
      .def("numel", &Tensor::numel)
      .def("cpu", &Tensor::cpu)
      .def("gpu", &Tensor::gpu)
      .def("clone", &Tensor::clone)
      .def("__repr__", &repr);

  m.def("relu", &mytensor::relu<float>, py::arg("x"));
  m.def("relu_backward", &mytensor::relu_backward<float>, py::arg("x"),
        py::arg("grad_output"));
  m.def("sigmoid", &mytensor::sigmoid<float>, py::arg("x"));
  m.def("sigmoid_backward", &mytensor::sigmoid_backward<float>, py::arg("y"),
        py::arg("grad_output"));
}