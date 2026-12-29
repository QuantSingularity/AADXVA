#include "aadxva/products/Products.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/xva/AadXvaSensitivityEngine.hpp"
#include "aadxva/xva/ExposureEngine.hpp"
#include "aadxva/xva/MvaByAadEngine.hpp"
#include "aadxva/xva/XvaCalculator.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace aadxva;
using namespace aadxva::products;
using namespace aadxva::xva;

PYBIND11_MODULE(aadxva_py, m) {
    m.doc() = "Python bindings for the AADXVA engine";
    const auto nogil = py::call_guard<py::gil_scoped_release>();

    py::class_<market::DiscountCurve>(m, "DiscountCurve")
        .def(py::init<double>())
        .def_property_readonly("rate", &market::DiscountCurve::rate);
    py::class_<market::SurvivalCurve>(m, "SurvivalCurve")
        .def(py::init<double>())
        .def("survival", &market::SurvivalCurve::survival);

    py::class_<sim::EquityParams>(m, "EquityParams")
        .def(py::init([](double spot, double vol, double dividend) {
                 return sim::EquityParams{spot, vol, dividend};
             }),
             py::arg("spot") = 100.0, py::arg("vol") = 0.2, py::arg("dividend") = 0.0)
        .def_readwrite("spot", &sim::EquityParams::spot)
        .def_readwrite("vol", &sim::EquityParams::vol)
        .def_readwrite("dividend", &sim::EquityParams::dividend);
    py::class_<sim::HullWhiteParams>(m, "HullWhiteParams")
        .def(py::init([](double a, double vol) { return sim::HullWhiteParams{a, vol}; }),
             py::arg("mean_reversion") = 0.1, py::arg("vol") = 0.008);
    py::class_<sim::HullWhiteModel>(m, "HullWhiteModel")
        .def(py::init([](double r, double a, double vol) {
                 return sim::HullWhiteModel{r, a, vol};
             }),
             py::arg("rate"), py::arg("mean_reversion") = 0.1, py::arg("vol") = 0.008)
        .def("bond", &sim::HullWhiteModel::bond);

    py::class_<sim::TimeGrid>(m, "TimeGrid")
        .def(py::init<double, int>())
        .def("__len__", &sim::TimeGrid::size)
        .def("__getitem__", [](const sim::TimeGrid& g, size_t i) {
            if (i >= g.size()) throw py::index_error();
            return g[i];
        });
    py::class_<sim::Scenarios>(m, "Scenarios")
        .def_readonly("paths", &sim::Scenarios::paths)
        .def_readonly("nodes", &sim::Scenarios::nodes)
        .def_readonly("underlyings", &sim::Scenarios::underlyings);
    py::class_<sim::ScenarioGenerator>(m, "ScenarioGenerator")
        .def(py::init<std::vector<sim::EquityParams>, const math::Matrix&,
                      const market::DiscountCurve&, const sim::HullWhiteParams&>(),
             py::arg("equities"), py::arg("correlation"), py::arg("curve"),
             py::arg("hull_white") = sim::HullWhiteParams{})
        .def("simulate", &sim::ScenarioGenerator::simulate, nogil);

    py::enum_<OptionType>(m, "OptionType")
        .value("Call", OptionType::Call)
        .value("Put", OptionType::Put);
    py::class_<AutocallableSpec>(m, "AutocallableSpec")
        .def(py::init<>())
        .def_readwrite("underlying", &AutocallableSpec::underlying)
        .def_readwrite("initial_spot", &AutocallableSpec::initialSpot)
        .def_readwrite("autocall_barrier", &AutocallableSpec::autocallBarrier)
        .def_readwrite("coupon_barrier", &AutocallableSpec::couponBarrier)
        .def_readwrite("coupon", &AutocallableSpec::coupon)
        .def_readwrite("notional", &AutocallableSpec::notional)
        .def_readwrite("observation_nodes", &AutocallableSpec::observationNodes);
    py::class_<Trade>(m, "Trade")
        .def_static("option", &Trade::option, py::arg("underlying"), py::arg("type"),
                    py::arg("strike"), py::arg("maturity"), py::arg("notional") = 1.0)
        .def_static("forward", &Trade::forward, py::arg("underlying"), py::arg("delivery"),
                    py::arg("maturity"), py::arg("notional") = 1.0)
        .def_static("autocallable", &Trade::autocallable);
    m.def("analytic_value", &analyticValue<double>, py::arg("trade"), py::arg("spot"),
          py::arg("vol"), py::arg("t"), py::arg("factor"), py::arg("dividend"), py::arg("rho"),
          py::arg("model"));

    py::class_<CsaParams>(m, "CsaParams")
        .def(py::init<>())
        .def_readwrite("collateralised", &CsaParams::collateralised)
        .def_readwrite("threshold", &CsaParams::threshold)
        .def_readwrite("independent_amount", &CsaParams::independentAmount)
        .def_readwrite("margin_period_of_risk_nodes", &CsaParams::marginPeriodOfRiskNodes);
    py::class_<ExposureProfiles>(m, "ExposureProfiles")
        .def_readonly("ee", &ExposureProfiles::ee)
        .def_readonly("ene", &ExposureProfiles::ene)
        .def_readonly("pfe", &ExposureProfiles::pfe)
        .def_readonly("discounted_epe", &ExposureProfiles::discountedEpe)
        .def_readonly("discounted_ene", &ExposureProfiles::discountedEne)
        .def_readonly("discounted_epe_csa", &ExposureProfiles::discountedEpeCsa)
        .def_readonly("discounted_ene_csa", &ExposureProfiles::discountedEneCsa)
        .def_readonly("im_proxy", &ExposureProfiles::imProxy);
    py::class_<ExposureEngine>(m, "ExposureEngine")
        .def(py::init<const sim::Scenarios&, const sim::TimeGrid&>(), py::keep_alive<1, 2>(),
             py::keep_alive<1, 3>())
        .def("add_trade", &ExposureEngine::addTrade, nogil)
        .def("compute_profiles", &ExposureEngine::computeProfiles, py::arg("csa"),
             py::arg("pfe_quantile") = 0.95, py::arg("im_mpor_years") = 10.0 / 252.0, nogil);

    py::class_<CreditParams>(m, "CreditParams")
        .def(py::init<>())
        .def_readwrite("lgd_counterparty", &CreditParams::lgdCounterparty)
        .def_readwrite("lgd_own", &CreditParams::lgdOwn)
        .def_readwrite("bilateral", &CreditParams::bilateral);
    py::class_<FundingParams>(m, "FundingParams")
        .def(py::init<>())
        .def_readwrite("funding_spread", &FundingParams::fundingSpread)
        .def_readwrite("mva_funding_spread", &FundingParams::mvaFundingSpread);
    py::class_<XvaResult>(m, "XvaResult")
        .def_readonly("cva", &XvaResult::cva)
        .def_readonly("dva", &XvaResult::dva)
        .def_readonly("fva", &XvaResult::fva)
        .def_readonly("fca", &XvaResult::fca)
        .def_readonly("fba", &XvaResult::fba)
        .def_readonly("mva", &XvaResult::mva)
        .def_readonly("total_xva", &XvaResult::totalXva);
    py::class_<XvaCalculator>(m, "XvaCalculator")
        .def(py::init<const sim::TimeGrid&, market::SurvivalCurve, market::SurvivalCurve,
                      CreditParams, FundingParams>(),
             py::keep_alive<1, 2>())
        .def("compute", &XvaCalculator::compute);

    py::class_<SensitivitySettings>(m, "SensitivitySettings")
        .def(py::init<>())
        .def_readwrite("counterparty_hazard", &SensitivitySettings::counterpartyHazard)
        .def_readwrite("own_hazard", &SensitivitySettings::ownHazard)
        .def_readwrite("lgd", &SensitivitySettings::lgd)
        .def_readwrite("csa", &SensitivitySettings::csa)
        .def_readwrite("barrier_smoothing", &SensitivitySettings::barrierSmoothing);
    py::class_<SensitivityResult>(m, "SensitivityResult")
        .def_readonly("delta_by_spot", &SensitivityResult::deltaBySpot)
        .def_readonly("vega_by_vol", &SensitivityResult::vegaByVol)
        .def_readonly("cva", &SensitivityResult::cva)
        .def_readonly("adjoint_seconds", &SensitivityResult::adjointSeconds)
        .def_readonly("bump_seconds", &SensitivityResult::bumpSeconds);
    py::class_<AadXvaSensitivityEngine>(m, "AadXvaSensitivityEngine")
        .def(py::init<const sim::Scenarios&, const sim::TimeGrid&, SensitivitySettings>(),
             py::arg("scenarios"), py::arg("grid"), py::arg("settings") = SensitivitySettings{},
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def("add_trade", &AadXvaSensitivityEngine::addTrade)
        .def("run", &AadXvaSensitivityEngine::run, nogil)
        .def("run_bump_and_revalue", &AadXvaSensitivityEngine::runBumpAndRevalue,
             py::arg("relative_bump") = 1e-4, nogil);

    py::class_<SimmProxy>(m, "SimmProxy")
        .def(py::init<std::vector<double>, math::Matrix, std::vector<double>>(),
             py::arg("delta_weights"), py::arg("correlation"),
             py::arg("vega_weights") = std::vector<double>{});
    py::class_<MvaByAadResult>(m, "MvaByAadResult")
        .def_readonly("forward_im_profile", &MvaByAadResult::forwardImProfile)
        .def_readonly("mva", &MvaByAadResult::mva)
        .def_readonly("aad_seconds", &MvaByAadResult::aadSeconds);
    py::class_<MvaByAadEngine>(m, "MvaByAadEngine")
        .def(py::init<const sim::Scenarios&, const sim::TimeGrid&>(), py::keep_alive<1, 2>(),
             py::keep_alive<1, 3>())
        .def("add_trade", &MvaByAadEngine::addTrade)
        .def("run", &MvaByAadEngine::run, nogil);
}
