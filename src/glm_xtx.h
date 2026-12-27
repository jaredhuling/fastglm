#pragma once
#include "../inst/include/glm.h"

// Resolve the versioned API in XtX's xtx_tiles.h at runtime. This keeps
// XtX optional at build time as well as for native fastglm fits.
class glm_xtx final : public glm {
    Rcpp::Function times, moments;
    Rcpp::List plan, products;
    bool tiled = false;
    VectorXd gaussian_beta;
    bool gaussian() const { return fam_code == fglm::FAM_GAUSSIAN_IDENTITY; }

    // Each worker writes only its own rows. The two tile buffers first
    // hold dmu/deta and V(mu), then W*z and W for XtX to reduce.
    struct Rows {
        const glm_xtx& fit;
        double *eta, *mu, *sw;
        bool initial;
    };
    static double working(const void *context, R_xlen_t first, int n, const double *xb,
                          const double *, double *rhs, double *weight) {
        const auto& rows = *static_cast<const Rows*>(context);
        const auto& f = rows.fit;
        if (first < 0 || first + n > f.nobs || !rhs || !weight)
            return std::numeric_limits<double>::quiet_NaN();
        Map<ArrayXd> e(rows.eta + first, n), m(rows.mu + first, n), sw(rows.sw + first, n);
        Map<ArrayXd> d(rhs, n), v(weight, n);
        const auto y = f.Y.array().segment(first, n);
        const auto prior = f.weights.array().segment(first, n);
        const auto off = f.offset.array().segment(first, n);
        // Family initialization and supplied starting predictors need not
        // equal X beta + offset. Use their original eta and mu on pass one.
        if (!rows.initial) {
            e = Map<const ArrayXd>(xb, n) + off;
            fglm::linkinv_block(f.fam_code, f.fam_params, e, m);
        }
        fglm::mu_eta_block(f.fam_code, f.fam_params, e, d);
        fglm::variance_block(f.fam_code, f.fam_params, m, v);
        sw = (prior * d.square() / v).sqrt();
        v = sw.square();
        d = v * ((e - off) + (y - m) / d);
        return fglm::dev_resids_sum_block(f.fam_code, f.fam_params, y, m, prior);
    }

    using Evaluate = SEXP (*)(SEXP, SEXP, SEXP, int, int, int, decltype(&working),
                              const void *, int, int, SEXP, int, SEXP, int);
    Evaluate evaluate;

    // Keep trial means and weights separate until the solver accepts
    // them. Reuse the idle var_mu and z vectors as the two output buffers.
    bool collect(bool initial) {
        if (!beta.allFinite()) return false;
        Rows rows{*this, eta.data(), initial ? mu.data() : var_mu.data(), z.data(), initial};
        Rcpp::NumericVector b(beta.data(), beta.data() + nvars);
        const int threads = fglm_par::effective_thread_setting();
        Rcpp::Shield<SEXP> ans(Rcpp::unwindProtect([&]() -> SEXP {
            return evaluate(plan, b, R_NilValue, 2, 0, threads, working, &rows,
                            0, 0, R_NilValue, 0, R_NilValue, 0);
        }));
        if (Rf_isNull(ans)) return false; // layout without a tile kernel
        products = Rcpp::List(ans);
        return std::isfinite(Rcpp::as<double>(products["value"]));
    }

    void update_eta() override {
        if (tiled && collect(false)) return;
        // General layouts and nonfinite trials use the ordinary GLM
        // updates, including fastglm's recovery by step halving.
        tiled = false;
        VectorXd xb = Rcpp::as<VectorXd>(times(beta));
        if (xb.size() != nobs) Rcpp::stop("invalid XtX product length");
        eta = xb + offset;
    }
    void update_mu() override { if (tiled) mu.swap(var_mu); else glm::update_mu(); }
    void update_dev_resids() override {
        if (!tiled) return glm::update_dev_resids();
        devold = dev;
        dev = Rcpp::as<double>(products["value"]);
    }
    void update_dev_resids_dont_update_old() override {
        if (!tiled) return glm::update_dev_resids_dont_update_old();
        dev = Rcpp::as<double>(products["value"]);
    }
    void update_var_mu() override { if (!tiled && !gaussian()) glm::update_var_mu(); }
    void update_mu_eta() override { if (!tiled && !gaussian()) glm::update_mu_eta(); }
    void update_z() override { if (!tiled && !gaussian()) glm::update_z(); }
    void update_w() override { if (tiled) w.swap(z); else if (!gaussian()) glm::update_w(); }

    // With the identity link both sides of the Gaussian equations are
    // fixed. Let fastglm factor and solve once, then reuse the full step
    // for its convergence checks, even if a trial step was shortened.
    void solve_wls(int iter) override {
        if (!gaussian()) return glm::solve_wls(iter);
        if (!factor_ready) {
            z = Y - offset;
            w = weights.cwiseSqrt();
            glm::solve_wls(iter);
            gaussian_beta = beta;
        } else {
            beta_prev = beta;
            beta = gaussian_beta;
        }
    }

    void accumulate_normal_equations() override {
        if (tiled) {
            XtWX_buf = Rcpp::as<MatrixXd>(products["info"]);
            Xtwz_buf = Rcpp::as<VectorXd>(products["gradient"]);
        } else {
            const bool unit = gaussian() && (weights.array() == 1.0).all();
            Rcpp::List m = unit ? moments(z, R_NilValue) : moments(z, w.cwiseProduct(w).eval());
            // design_products returns the Gram and RHS in requested order.
            XtWX_buf = Rcpp::as<MatrixXd>(m[0]);
            Xtwz_buf = Rcpp::as<VectorXd>(m[1]);
        }
        if (XtWX_buf.rows() != nvars || XtWX_buf.cols() != nvars || Xtwz_buf.size() != nvars)
            Rcpp::stop("invalid XtX moments");
    }

    void finalize_inference(int iter) override {
        // After an iteration limit the solver can have restored an earlier
        // predictor. Rebuild its information from the reported eta and mu.
        tiled = false;
        GlmBase<VectorXd, MatrixXd>::finalize_inference(iter);
    }

public:
    void init_parms(const Map<VectorXd>& start, const Map<VectorXd>& m, const Map<VectorXd>& e) override {
        beta = start;
        mu = m;
        eta = e;
        rank = nvars;
        tiled = !gaussian() && collect(true);
        update_dev_resids();
    }

    // The empty design gives Eigen the coefficient count without allocating n*p.
    glm_xtx(Rcpp::List ops, Eigen::Index p, const Map<VectorXd>& y,
            const Map<VectorXd>& weights, const Map<VectorXd>& offset,
            Function& variance, Function& mu_eta, Function& linkinv, Function& dev_resids,
            Function& valideta, Function& validmu, double tol, int maxit, int type,
            int family, const fglm::FamilyParams& params)
        : glm(MatrixXd(0, p), y, weights, offset, variance, mu_eta, linkinv, dev_resids,
              valideta, validmu, tol, maxit, type, false, family, params),
          times(ops["times"]), moments(ops["moments"]), plan(ops["plan"]),
          evaluate(reinterpret_cast<Evaluate>(R_GetCCallable("XtX", "xtx_eval_v4"))) {
        if ((type != 2 && type != 3) ||
            (!gaussian() && family != fglm::FAM_BINOMIAL_LOGIT && family != fglm::FAM_POISSON_LOG))
            Rcpp::stop("unsupported XtX solver or family");
        // R knows whether eta came from the supplied coefficients.
        // Preserve first-step halving without forming the design again.
        start_consistent = Rcpp::as<bool>(ops["start_consistent"]);
    }
};
