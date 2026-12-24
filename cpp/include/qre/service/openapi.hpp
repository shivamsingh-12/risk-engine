#pragma once
#include <string_view>

//Phase 27: the service's contract, served at /openapi.json. Tests check that every path here is answered by the
//service and that the examples validate against the schemas (python_reference/tests/test_service.py).
namespace qre::service::openapi{
    inline std::string_view spec(){
        static constexpr std::string_view s = R"JSON({
  "openapi": "3.1.0",
  "info": {
    "title": "qre risk service",
    "version": "1.0.0",
    "description": "The qre C++ risk engine over HTTP: next-day VaR and Expected Shortfall by nine methods, rolling backtests with coverage tests, and Black-Scholes prices and Greeks. Losses are positive fractions of portfolio value. Bad input is a 422 that names the field by JSON pointer.",
    "license": {"name": "MIT", "identifier": "MIT"}
  },
  "servers": [{"url": "http://127.0.0.1:8090"}],
  "paths": {
    "/v1/var": {
      "post": {
        "operationId": "var",
        "summary": "Next-day VaR and ES of a portfolio",
        "requestBody": {"required": true, "content": {"application/json": {
          "schema": {"allOf": [{"$ref": "#/components/schemas/PortfolioRequest"}], "unevaluatedProperties": false},
          "example": {"returns": [[0.01, -0.02], [0.003, 0.004], [-0.015, 0.01], [0.02, -0.005], [-0.01, 0.0]], "weights": [0.6, 0.4], "confidence": [0.99, 0.975], "methods": ["historical", "parametric"], "value": 1000000}
        }}},
        "responses": {
          "200": {"description": "One result per method and confidence level", "headers": {"X-Cache": {"$ref": "#/components/headers/XCache"}, "traceparent": {"$ref": "#/components/headers/Traceparent"}},
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/VarResponse"}}}},
          "400": {"$ref": "#/components/responses/BadJson"},
          "415": {"$ref": "#/components/responses/Error"},
          "422": {"$ref": "#/components/responses/Invalid"}
        }
      }
    },
    "/v1/backtest": {
      "post": {
        "operationId": "backtest",
        "summary": "Rolling backtest of each method",
        "description": "Every day after the first window, forecast the next day from the window before it, then compare with that day's loss. At most 20,000 forecasts in all, and 2,000 for the GARCH methods, which refit every day.",
        "requestBody": {"required": true, "content": {"application/json": {
          "schema": {"allOf": [{"$ref": "#/components/schemas/PortfolioRequest"}, {"properties": {"confidence": {"type": "number", "exclusiveMinimum": 0.5, "exclusiveMaximum": 1}, "include_series": {"type": "boolean", "default": false, "description": "also return each day's VaR, ES and loss"}}}], "unevaluatedProperties": false}
        }}},
        "responses": {
          "200": {"description": "Summary per method", "headers": {"X-Cache": {"$ref": "#/components/headers/XCache"}},
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/BacktestResponse"}}}},
          "400": {"$ref": "#/components/responses/BadJson"},
          "415": {"$ref": "#/components/responses/Error"},
          "422": {"$ref": "#/components/responses/Invalid"}
        }
      }
    },
    "/v1/options/price": {
      "post": {
        "operationId": "optionsPrice",
        "summary": "Black-Scholes prices and Greeks (European, no dividends)",
        "requestBody": {"required": true, "content": {"application/json": {
          "schema": {"$ref": "#/components/schemas/OptionsRequest"},
          "example": {"options": [{"type": "call", "spot": 100, "strike": 105, "rate": 0.04, "vol": 0.2, "time": 0.5}]}
        }}},
        "responses": {
          "200": {"description": "One result per option, in order", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/OptionsResponse"}}}},
          "400": {"$ref": "#/components/responses/BadJson"},
          "415": {"$ref": "#/components/responses/Error"},
          "422": {"$ref": "#/components/responses/Invalid"}
        }
      }
    },
    "/v1/methods": {
      "get": {"operationId": "methods", "summary": "The VaR methods",
        "responses": {"200": {"description": "Names and one-line descriptions", "content": {"application/json": {"schema": {
          "type": "object", "required": ["methods"],
          "properties": {"methods": {"type": "array", "items": {"type": "object", "required": ["name", "garch", "summary"],
            "properties": {"name": {"$ref": "#/components/schemas/Method"}, "garch": {"type": "boolean"}, "summary": {"type": "string"}}}}}}}}}}}
    },
    "/healthz": {"get": {"operationId": "health", "summary": "The process is up", "responses": {"200": {"description": "ok", "content": {"application/json": {"schema": {"type": "object", "properties": {"status": {"const": "ok"}}}}}}}}},
    "/readyz": {"get": {"operationId": "ready", "summary": "Accepting work (503 while draining after SIGTERM)", "responses": {"200": {"description": "ready"}, "503": {"$ref": "#/components/responses/Error"}}}},
    "/metrics": {"get": {"operationId": "metrics", "summary": "Prometheus metrics", "responses": {"200": {"description": "Prometheus text format 0.0.4", "content": {"text/plain": {"schema": {"type": "string"}}}}}}},
    "/openapi.json": {"get": {"operationId": "openapi", "summary": "This document", "responses": {"200": {"description": "OpenAPI 3.1", "content": {"application/json": {"schema": {"type": "object"}}}}}}}
  },
  "components": {
    "headers": {
      "XCache": {"description": "hit: answered from the cache, or by waiting for an identical request in flight; miss: computed", "schema": {"enum": ["hit", "miss"]}},
      "Traceparent": {"description": "W3C Trace Context of this request's span; continues the caller's trace if it sent one", "schema": {"type": "string"}}
    },
    "responses": {
      "Error": {"description": "Error", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Error"}}}},
      "BadJson": {"description": "The body is not JSON", "content": {"application/json": {"schema": {"allOf": [{"$ref": "#/components/schemas/Error"}, {"required": ["offset"], "properties": {"offset": {"type": "integer"}}}]}}}},
      "Invalid": {"description": "A field is missing or out of range", "content": {"application/json": {"schema": {"allOf": [{"$ref": "#/components/schemas/Error"}, {"properties": {"path": {"type": "string", "description": "JSON pointer to the field"}}}]}}}}
    },
    "schemas": {
      "Error": {"type": "object", "required": ["error"], "properties": {"error": {"type": "string"}}},
      "Method": {"enum": ["historical", "parametric", "monte_carlo", "ewma", "fhs", "garch", "fhs_garch", "garch_t", "garch_evt", "hmm"]},
      "Level": {"type": "number", "exclusiveMinimum": 0.5, "exclusiveMaximum": 1},
      "PortfolioRequest": {
        "type": "object",
        "description": "Give prices (rows of days, columns of assets, oldest first) or simple daily returns, and one weight per asset as a fraction of portfolio value (negative: short). Weights are used as given.",
        "required": ["weights"],
        "oneOf": [{"required": ["prices"]}, {"required": ["returns"]}],
        "properties": {
          "prices": {"type": "array", "minItems": 3, "maxItems": 10000, "items": {"type": "array", "minItems": 1, "maxItems": 100, "items": {"type": "number", "exclusiveMinimum": 0}}},
          "returns": {"type": "array", "minItems": 2, "maxItems": 9999, "items": {"type": "array", "minItems": 1, "maxItems": 100, "items": {"type": "number", "exclusiveMinimum": -1, "maximum": 10}}},
          "weights": {"type": "array", "minItems": 1, "maxItems": 100, "items": {"type": "number", "minimum": -10, "maximum": 10}},
          "window": {"type": "integer", "minimum": 2, "description": "Days of returns per forecast; default 250, or all there are"},
          "confidence": {"oneOf": [{"$ref": "#/components/schemas/Level"}, {"type": "array", "minItems": 1, "maxItems": 5, "items": {"$ref": "#/components/schemas/Level"}}], "default": 0.99},
          "methods": {"type": "array", "minItems": 1, "maxItems": 10, "uniqueItems": true, "items": {"$ref": "#/components/schemas/Method"}, "default": ["historical", "parametric", "ewma", "fhs"]},
          "value": {"type": "number", "exclusiveMinimum": 0, "default": 1, "description": "Portfolio value; *_value fields are losses in its units"},
          "lambda": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "default": 0.94, "description": "EWMA decay (ewma, fhs)"},
          "n_paths": {"type": "integer", "minimum": 100, "maximum": 200000, "default": 20000, "description": "Monte Carlo paths"},
          "seed": {"type": "integer", "minimum": 0, "default": 42}
        }
      },
      "VarResponse": {
        "type": "object", "required": ["rows", "assets", "window", "value", "results"],
        "properties": {
          "rows": {"type": "integer"}, "assets": {"type": "integer"}, "window": {"type": "integer"}, "value": {"type": "number"},
          "results": {"type": "array", "items": {"type": "object", "required": ["method", "confidence", "var", "es", "var_value", "es_value"],
            "properties": {"method": {"$ref": "#/components/schemas/Method"}, "confidence": {"type": "number"},
              "var": {"type": "number"}, "es": {"type": "number"}, "var_value": {"type": "number"}, "es_value": {"type": "number"}}}}
        }
      },
      "Test": {"type": "object", "required": ["lr", "p_value"], "properties": {"lr": {"type": ["number", "null"]}, "p_value": {"type": ["number", "null"]}}},
      "BacktestResponse": {
        "type": "object", "required": ["rows", "window", "confidence", "results"],
        "properties": {
          "rows": {"type": "integer"}, "window": {"type": "integer"}, "confidence": {"type": "number"},
          "results": {"type": "array", "items": {"type": "object",
            "required": ["method", "forecasts", "breaches", "breach_rate", "expected_rate", "kupiec", "christoffersen", "conditional_coverage", "traffic_light", "z2"],
            "properties": {
              "method": {"$ref": "#/components/schemas/Method"}, "forecasts": {"type": "integer"}, "breaches": {"type": "integer"},
              "breach_rate": {"type": "number"}, "expected_rate": {"type": "number"},
              "kupiec": {"$ref": "#/components/schemas/Test"}, "christoffersen": {"$ref": "#/components/schemas/Test"}, "conditional_coverage": {"$ref": "#/components/schemas/Test"},
              "traffic_light": {"enum": ["green", "yellow", "red"]}, "z2": {"type": ["number", "null"]},
              "var": {"type": "array", "items": {"type": "number"}}, "es": {"type": "array", "items": {"type": "number"}}, "loss": {"type": "array", "items": {"type": "number"}}
            }}}
        }
      },
      "OptionsRequest": {
        "type": "object", "required": ["options"], "additionalProperties": false,
        "properties": {"options": {"type": "array", "minItems": 1, "maxItems": 10000, "items": {
          "type": "object", "required": ["type", "spot", "strike", "vol", "time"], "additionalProperties": false,
          "properties": {
            "type": {"enum": ["call", "put"]}, "spot": {"type": "number", "exclusiveMinimum": 0}, "strike": {"type": "number", "exclusiveMinimum": 0},
            "rate": {"type": "number", "minimum": -0.5, "maximum": 1, "default": 0}, "vol": {"type": "number", "exclusiveMinimum": 0, "maximum": 10, "description": "annualized"},
            "time": {"type": "number", "exclusiveMinimum": 0, "maximum": 100, "description": "years to expiry"}
          }}}}
      },
      "OptionsResponse": {
        "type": "object", "required": ["results"],
        "properties": {"results": {"type": "array", "items": {"type": "object", "required": ["price", "delta", "gamma", "vega", "theta", "rho"],
          "properties": {"price": {"type": "number"}, "delta": {"type": "number"}, "gamma": {"type": "number"},
            "vega": {"type": "number", "description": "per 1.00 of volatility"}, "theta": {"type": "number", "description": "per year"}, "rho": {"type": "number", "description": "per 1.00 of rate"}}}}}
      }
    }
  }
})JSON";
        return s;
    }
}
