// Python bindings for AADXVA. Exposes the scenario generator, exposure
// engine, XVA calculator, adjoint sensitivity engine, and MVA-by-AAD engine
// so the C++ core can be driven from a notebook, matching the pybind11 layer
// used across the rest of the QuantSingularity toolchain (BTOS, radonlab-cpp).

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "aadxva/market/Curves.hpp"
#include "aadxva/products/Autocallable.hpp"
#include "aadxva/products/Instruments.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/xva/AadXvaSensitivityEngine.hpp"
#include "aadxva/xva/ExposureEngine.hpp"
#include "aadxva/xva/MvaByAadEngine.hpp"
#include "aadxva/xva/SimmDeltaProxy.hpp"
#include "aadxva/xva/WrongWayRiskEngine.hpp"
#include "aadxva/xva/XvaCalculator.hpp"

namespace py = pybind11;
using namespace aadxva;

PYBIND11_MODULE(aadxva_py, m) {
    m.doc() = "AADXVA: adjoint automatic differentiation XVA engine for equity derivatives";

    py::class_<market::DiscountCurve>(m, "DiscountCurve")
        .def(py::init<double>(), py::arg("rate"))
        .def("discount", &market::DiscountCurve::discount)
        .def_property_readonly("rate", &market::DiscountCurve::rate);

    py::class_<market::SurvivalCurve>(m, "SurvivalCurve")
        .def(py::init<double>(), py::arg("hazard"))
        .def("survival", &market::SurvivalCurve::survival)
        .def_property_readonly("hazard", &market::SurvivalCurve::hazard);

    py::class_<sim::EquityParams>(m, "EquityParams")
        .def(py::init<>())
        .def_readwrite("spot", &sim::EquityParams::spot)
        .def_readwrite("vol", &sim::EquityParams::vol)
        .def_readwrite("dividend", &sim::EquityParams::dividend);

    py::class_<sim::TimeGrid>(m, "TimeGrid")
        .def(py::init<double, int>(), py::arg("horizon"), py::arg("steps"))
        .def("__len__", &sim::TimeGrid::size)
        .def("times", &sim::TimeGrid::times);

    py::class_<sim::Scenarios>(m, "Scenarios")
        .def_readonly("paths", &sim::Scenarios::paths)
        .def_readonly("nodes", &sim::Scenarios::nodes)
        .def_readonly("underlyings", &sim::Scenarios::underlyings)
        .def("spot", &sim::Scenarios::spot)
        .def("discount", &sim::Scenarios::discount);

    py::class_<sim::HullWhiteParams>(m, "HullWhiteParams")
        .def(py::init<>())
        .def_readwrite("mean_reversion", &sim::HullWhiteParams::meanReversion)
        .def_readwrite("vol", &sim::HullWhiteParams::vol);

    py::class_<sim::ScenarioGenerator>(m, "ScenarioGenerator")
        .def(py::init<const std::vector<sim::EquityParams>&, const math::Matrix&,
                      const market::DiscountCurve&, const sim::HullWhiteParams&>(),
             py::arg("equities"), py::arg("correlation"), py::arg("curve"),
             py::arg("hull_white") = sim::HullWhiteParams{})
        .def("simulate", &sim::ScenarioGenerator::simulate,
             py::arg("grid"), py::arg("paths"), py::arg("seed"));

    py::enum_<products::OptionType>(m, "OptionType")
        .value("Call", products::OptionType::Call)
        .value("Put", products::OptionType::Put);

    py::class_<products::EuropeanOption, std::shared_ptr<products::EuropeanOption>>(m, "EuropeanOption")
        .def(py::init<size_t, products::OptionType, double, double, double>(),
             py::arg("underlying"), py::arg("type"), py::arg("strike"),
             py::arg("maturity"), py::arg("notional") = 1.0);

    py::class_<products::EquityForward, std::shared_ptr<products::EquityForward>>(m, "EquityForward")
        .def(py::init<size_t, double, double, double>(),
             py::arg("underlying"), py::arg("delivery_price"), py::arg("maturity"),
             py::arg("notional") = 1.0);

    py::class_<products::AutocallableSpec>(m, "AutocallableSpec")
        .def(py::init<>())
        .def_readwrite("underlying", &products::AutocallableSpec::underlying)
        .def_readwrite("initial_spot", &products::AutocallableSpec::initialSpot)
        .def_readwrite("autocall_barrier", &products::AutocallableSpec::autocallBarrier)
        .def_readwrite("coupon_barrier", &products::AutocallableSpec::couponBarrier)
        .def_readwrite("coupon", &products::AutocallableSpec::coupon)
        .def_readwrite("notional", &products::AutocallableSpec::notional)
        .def_readwrite("observation_nodes", &products::AutocallableSpec::observationNodes);

    py::class_<products::AutocallablePricer>(m, "AutocallablePricer")
        .def(py::init<products::AutocallableSpec, market::DiscountCurve>())
        .def("conditional_values", &products::AutocallablePricer::conditionalValues);

    py::class_<xva::CsaParams>(m, "CsaParams")
        .def(py::init<>())
        .def_readwrite("collateralised", &xva::CsaParams::collateralised)
        .def_readwrite("threshold", &xva::CsaParams::threshold)
        .def_readwrite("independent_amount", &xva::CsaParams::independentAmount)
        .def_readwrite("margin_period_of_risk_nodes", &xva::CsaParams::marginPeriodOfRiskNodes);

    py::class_<xva::ExposureProfiles>(m, "ExposureProfiles")
        .def_readonly("ee", &xva::ExposureProfiles::ee)
        .def_readonly("ene", &xva::ExposureProfiles::ene)
        .def_readonly("pfe", &xva::ExposureProfiles::pfe)
        .def_readonly("discounted_epe", &xva::ExposureProfiles::discountedEpe)
        .def_readonly("discounted_ene", &xva::ExposureProfiles::discountedEne)
        .def_readonly("discounted_epe_csa", &xva::ExposureProfiles::discountedEpeCsa)
        .def_readonly("discounted_ene_csa", &xva::ExposureProfiles::discountedEneCsa)
        .def_readonly("im_proxy", &xva::ExposureProfiles::imProxy);

    py::class_<xva::ExposureEngine>(m, "ExposureEngine")
        .def(py::init<const sim::Scenarios&, const sim::TimeGrid&, const std::vector<double>&, double>(),
             py::arg("scenarios"), py::arg("grid"), py::arg("vols"), py::arg("flat_rate"),
             // ExposureEngine stores const references to scenarios/grid rather than
             // copies (they can be large: paths x nodes x underlyings). keep_alive
             // ties the lifetime of those two Python arguments to this engine
             // instance, so they cannot be garbage-collected out from under it --
             // without this, an engine built from a helper function whose scenarios
             // or grid go out of scope becomes a dangling reference the moment the
             // Python objects are collected, and later calls (e.g. compute_profiles)
             // read freed memory.
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def("add_european_option", [](xva::ExposureEngine& self, std::shared_ptr<products::EuropeanOption> t) {
            self.addTrade(t);
        })
        .def("add_forward", [](xva::ExposureEngine& self, std::shared_ptr<products::EquityForward> t) {
            self.addTrade(t);
        })
        .def("add_precomputed", &xva::ExposureEngine::addPrecomputed)
        .def("compute_profiles", &xva::ExposureEngine::computeProfiles,
             py::arg("csa"), py::arg("pfe_quantile") = 0.95);

    py::class_<xva::CreditParams>(m, "CreditParams")
        .def(py::init<>())
        .def_readwrite("lgd_counterparty", &xva::CreditParams::lgdCounterparty)
        .def_readwrite("lgd_own", &xva::CreditParams::lgdOwn);

    py::class_<xva::FundingParams>(m, "FundingParams")
        .def(py::init<>())
        .def_readwrite("funding_spread", &xva::FundingParams::fundingSpread)
        .def_readwrite("mva_funding_spread", &xva::FundingParams::mvaFundingSpread);

    py::class_<xva::XvaResult>(m, "XvaResult")
        .def_readonly("cva", &xva::XvaResult::cva)
        .def_readonly("dva", &xva::XvaResult::dva)
        .def_readonly("fva", &xva::XvaResult::fva)
        .def_readonly("fca", &xva::XvaResult::fca)
        .def_readonly("fba", &xva::XvaResult::fba)
        .def_readonly("mva", &xva::XvaResult::mva)
        .def_readonly("total_xva", &xva::XvaResult::totalXva);

    py::class_<xva::XvaCalculator>(m, "XvaCalculator")
        .def(py::init<const sim::TimeGrid&, market::SurvivalCurve, market::SurvivalCurve,
                      xva::CreditParams, xva::FundingParams>())
        .def("compute", &xva::XvaCalculator::compute);

    py::class_<xva::AadTradeSpec>(m, "AadTradeSpec")
        .def(py::init<>())
        .def_readwrite("underlying", &xva::AadTradeSpec::underlying)
        .def_readwrite("type", &xva::AadTradeSpec::type)
        .def_readwrite("strike", &xva::AadTradeSpec::strike)
        .def_readwrite("maturity", &xva::AadTradeSpec::maturity)
        .def_readwrite("notional", &xva::AadTradeSpec::notional);

    py::class_<xva::SensitivityResult>(m, "SensitivityResult")
        .def_readonly("delta_by_spot", &xva::SensitivityResult::deltaBySpot)
        .def_readonly("vega_by_vol", &xva::SensitivityResult::vegaByVol)
        .def_readonly("cva", &xva::SensitivityResult::cva)
        .def_readonly("adjoint_seconds", &xva::SensitivityResult::adjointSeconds)
        .def_readonly("bump_seconds", &xva::SensitivityResult::bumpSeconds)
        .def_readonly("tape_nodes", &xva::SensitivityResult::tapeNodes);

    py::class_<xva::AadXvaSensitivityEngine>(m, "AadXvaSensitivityEngine")
        .def(py::init<std::vector<double>, std::vector<double>, math::Matrix, double, double>(),
             py::arg("spots"), py::arg("vols"), py::arg("correlation"),
             py::arg("flat_rate"), py::arg("hazard"))
        .def("add_trade", &xva::AadXvaSensitivityEngine::addTrade)
        .def("run", &xva::AadXvaSensitivityEngine::run,
             py::arg("horizon"), py::arg("steps"), py::arg("paths"), py::arg("seed"))
        .def("run_bump_and_revalue", &xva::AadXvaSensitivityEngine::runBumpAndRevalue,
             py::arg("horizon"), py::arg("steps"), py::arg("paths"), py::arg("seed"), py::arg("bump") = 1e-4);

    py::class_<xva::SimmDeltaProxy>(m, "SimmDeltaProxy")
        .def(py::init<std::vector<double>, math::Matrix>());

    py::class_<xva::MvaTradeSpec>(m, "MvaTradeSpec")
        .def(py::init<>())
        .def_readwrite("underlying", &xva::MvaTradeSpec::underlying)
        .def_readwrite("type", &xva::MvaTradeSpec::type)
        .def_readwrite("strike", &xva::MvaTradeSpec::strike)
        .def_readwrite("maturity", &xva::MvaTradeSpec::maturity)
        .def_readwrite("notional", &xva::MvaTradeSpec::notional);

    py::class_<xva::MvaResult>(m, "MvaResult")
        .def_readonly("forward_im_profile", &xva::MvaResult::forwardImProfile)
        .def_readonly("mva", &xva::MvaResult::mva)
        .def_readonly("aad_seconds", &xva::MvaResult::aadSeconds);

    py::class_<xva::MvaByAadEngine>(m, "MvaByAadEngine")
        .def(py::init<>())
        .def("add_trade", &xva::MvaByAadEngine::addTrade)
        .def("run", &xva::MvaByAadEngine::run,
             py::arg("scenarios"), py::arg("grid"), py::arg("vols"), py::arg("rate"),
             py::arg("simm"), py::arg("counterparty_curve"), py::arg("own_curve"),
             py::arg("mva_funding_spread"));

    py::class_<xva::CirHazardParams>(m, "CirHazardParams")
        .def(py::init<>())
        .def_readwrite("kappa", &xva::CirHazardParams::kappa)
        .def_readwrite("theta", &xva::CirHazardParams::theta)
        .def_readwrite("sigma", &xva::CirHazardParams::sigma)
        .def_readwrite("h0", &xva::CirHazardParams::h0)
        .def_readwrite("correlation_with_equity", &xva::CirHazardParams::correlationWithEquity);

    py::class_<xva::WrongWayRiskEngine>(m, "WrongWayRiskEngine")
        .def(py::init<xva::CirHazardParams>())
        .def("simulate_hazard_paths", &xva::WrongWayRiskEngine::simulateHazardPaths)
        .def_static("survival_from_hazard", &xva::WrongWayRiskEngine::survivalFromHazard)
        .def("cva_with_wrong_way_risk", &xva::WrongWayRiskEngine::cvaWithWrongWayRisk);
}
