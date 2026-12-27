#ifndef GLM_H
#define GLM_H

#include "glm_base.h"
#include "families.h"
#include "bias_reduction.h"
#include "chunk_source.h"
#include "prepared_glm.h"
#include "boundary_step.h"

using Eigen::ArrayXd;
using Eigen::FullPivHouseholderQR;
using Eigen::ColPivHouseholderQR;
using Eigen::ComputeThinU;
using Eigen::ComputeThinV;
using Eigen::HouseholderQR;
using Eigen::JacobiSVD;
using Eigen::BDCSVD;
using Eigen::LDLT;
using Eigen::LLT;
using Eigen::Lower;
using Eigen::Map;
using Eigen::MatrixXd;
using Eigen::SelfAdjointEigenSolver;
using Eigen::SelfAdjointView;
using Eigen::TriangularView;
using Eigen::VectorXd;
using Eigen::Upper;
using Eigen::EigenBase;

// Eigen 5 takes the SVD computation options as a class template parameter and
// deprecates passing them to compute(); Eigen 3.4 has no such parameter.
#if EIGEN_VERSION_AT_LEAST(3, 4, 90)
typedef BDCSVD<MatrixXd, ComputeThinU | ComputeThinV> ThinBDCSVD;
inline void compute_thin_svd(ThinBDCSVD &svd, const MatrixXd &x) { svd.compute(x); }
#else
typedef BDCSVD<MatrixXd> ThinBDCSVD;
inline void compute_thin_svd(ThinBDCSVD &svd, const MatrixXd &x) { svd.compute(x, ComputeThinU | ComputeThinV); }
#endif


class glm: public GlmBase<Eigen::VectorXd, Eigen::MatrixXd> //Eigen::SparseVector<double>
{
protected:


    
    typedef double Double;
    typedef Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> Matrix;
    typedef Eigen::Matrix<double, Eigen::Dynamic, 1> Vector;
    typedef Eigen::Map<const Matrix> MapMat;
    typedef Eigen::Map<const Vector> MapVec;
    typedef const Eigen::Ref<const Matrix> ConstGenericMatrix;
    typedef const Eigen::Ref<const Vector> ConstGenericVector;
    typedef Eigen::SparseMatrix<double> SpMat;
    typedef Eigen::SparseVector<double> SparseVector;
    
    typedef MatrixXd::Index                                 Index;
    typedef MatrixXd::Scalar                                Scalar;
    typedef MatrixXd::RealScalar                            RealScalar;
    typedef ColPivHouseholderQR<MatrixXd>::PermutationType  Permutation;
    typedef Permutation::IndicesType                        Indices;
    
    const Eigen::Ref<const MatrixXd> X;
    const Map<VectorXd> Y;
    const Map<VectorXd> weights;
    const Map<VectorXd> offset;
    
    Function variance_fun;
    Function mu_eta_fun;
    Function linkinv;
    Function dev_resids_fun;
    Function valideta;
    Function validmu;
    
    double tol;
    int maxit;
    int type;
    bool is_big_matrix;
    int rank;
    int fam_code;   // fglm::FamilyCode; -1 = unknown (use R callbacks)
    fglm::FamilyParams fam_params;  // theta / var_power / link_power for params-aware families
    bool firth_;                    // true = Firth bias-reduced score
    double log_det_XtWX_;           // log|X'WX| from most recent solve_wls (used by Firth)
    MatrixXd A_prev;                // (X'WX)^{-1} for the leverages of the row-block path
    bool     A_prev_available;
    fglm::GammaWeightGroups dispersion_weight_groups;
    VectorXd gamma_adjustment;
    double gamma_step_phi = 1;
    bool gamma_step_failed = false;
    bool gamma_initial_consistent = false;
    // The initial linear predictor is offset + X * start, so the deviance at
    // the start can be compared with that of the first update.
    bool start_consistent = false;
    bool firth_step_failed = false;
    bool firth_step_limited = false;
    bool firth_step_halved_ = false;   // a step of the current iteration was halved
    int firth_step_reductions = 0;
    fglm::BinomialFirthWorking binomial_working;
    bool binomial_current=false;
    void refresh_binomial_working() {
        if(!binomial_current) {
            // A proposed step may be nonfinite before step control. Defer
            // validation until the accepted state supplies a scoring update.
            binomial_working.update(fam_code,eta,Y,weights,true,false);
            binomial_current=true;
        }
    }
    
    
    FullPivHouseholderQR<MatrixXd> FPQR;
    ColPivHouseholderQR<MatrixXd> PQR;
    ThinBDCSVD bSVD;
    HouseholderQR<MatrixXd> QR;
    LLT<MatrixXd>  Ch;
    LDLT<MatrixXd> ChD;
    JacobiSVD<MatrixXd>  UDV;
    
    SelfAdjointEigenSolver<MatrixXd> eig;
    
    Permutation                  Pmat;
    MatrixXd                     Rinv;
    VectorXd                     effects;

    // Pre-allocated solver workspace, reused across IRLS iterations.
    // Avoids one n*p alloc and one n alloc per iteration in solve_wls().
    // For method 2/3 (except dense bias-reduced fits), WX is left empty -- we
    // accumulate X'WX and X'Wz directly via row-block kernels and never
    // materialize the n*p product.
    MatrixXd                     WX;     // w.asDiagonal() * X (dense path only)
    VectorXd                     wz;     // w .* z
    MatrixXd                     XtWX_buf;
    VectorXd                     Xtwz_buf; // for streaming accumulation
    MatrixXd                     block_buf;    // row-block workspace for the fused X'WX kernel
    VectorXd                     wz_block_buf;
    fglm::RowBlockPool           block_pool;   // row-block workspaces of the threaded kernels
    bool                         use_streaming;
    bool                         constant_weights;
    bool                         factor_ready = false;
    VectorXd                     constant_leverages;
    VectorXd                     streaming_gamma_adjustment;
    const PreparedGlmInfo*       prepared_info;
    
    RealScalar threshold() const 
    {
        //return m_usePrescribedThreshold ? m_prescribedThreshold
        //: numeric_limits<double>::epsilon() * nvars; 
        return numeric_limits<double>::epsilon() * nvars; 
    }
    
    // from RcppEigen
    inline ArrayXd Dplus(const ArrayXd& d) 
    {
        ArrayXd   di(d.size());
        double  comp(d.maxCoeff() * threshold());
        for (int j = 0; j < d.size(); ++j) di[j] = (d[j] < comp) ? 0. : 1./d[j];
        rank          = (di != 0.).count();
        return di;
    }
    
    // X' W X (lower triangle) from the pre-multiplied WX = w * X, summed over
    // fixed row blocks by the deterministic reductions (chunk_source.h).
    void update_XtWX()
    {
        fglm::accumulate_crossprod_blocked(WX, XtWX_buf, -1, &block_pool);
    }

    // WX = w * X, formed over fixed row blocks (in parallel when there are
    // several). Each entry is a single product, so the split does not change
    // it.
    void form_WX()
    {
        if (WX.rows() != nobs || WX.cols() != nvars) WX.resize(nobs, nvars);
        fglm_par::parallel_blocks(nobs, fglm::default_chunk_rows(), [&](Eigen::Index r, Eigen::Index k) {
            WX.middleRows(r, k).noalias() = w.segment(r, k).asDiagonal() * X.middleRows(r, k);
        });
    }

    // WX' v summed over fixed row blocks.
    VectorXd WX_adjoint_times(const VectorXd& v)
    {
        VectorXd out;
        fglm::accumulate_xtv_blocked(WX, v, out, -1, &block_pool);
        return out;
    }

    // Whether X'WX and X'Wz are accumulated from row blocks of X without
    // forming the weighted design: Cholesky methods, except dense
    // bias-reduced fits, whose exact leverages need WX.
    static bool blocked_normal_equations(int type_, bool is_big_matrix_, bool firth_flag)
    {
        return (type_ == 2 || type_ == 3) && (is_big_matrix_ || !firth_flag);
    }

    virtual void update_mu_eta() override
    {
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> e(eta.data(), eta.size());
            Eigen::Map<Eigen::ArrayXd>       d(mu_eta.data(), mu_eta.size());
            fglm::mu_eta(fam_code, fam_params, e, d);
            if(firth_ && fglm::bounded_firth_predictors(fam_code)) {
                refresh_binomial_working();binomial_working.validate();
            }
            return;
        }
        NumericVector mu_eta_nv = mu_eta_fun(eta);
        std::copy(mu_eta_nv.begin(), mu_eta_nv.end(), mu_eta.data());
    }

    virtual void update_var_mu() override
    {
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> m(mu.data(), mu.size());
            Eigen::Map<Eigen::ArrayXd>       v(var_mu.data(), var_mu.size());
            fglm::variance(fam_code, fam_params, m, v);
            return;
        }
        NumericVector var_mu_nv = variance_fun(mu);
        std::copy(var_mu_nv.begin(), var_mu_nv.end(), var_mu.data());
    }

    virtual void update_mu() override
    {
        // mu <- linkinv(eta <- eta + offset)
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> e(eta.data(), eta.size());
            Eigen::Map<Eigen::ArrayXd>       m(mu.data(), mu.size());
            fglm::linkinv(fam_code, fam_params, e, m);
            return;
        }
        NumericVector mu_nv = linkinv(eta);
        std::copy(mu_nv.begin(), mu_nv.end(), mu.data());
    }
    
    virtual void update_eta() override
    {
        binomial_current=false;
        // eta <- drop(x %*% beta) + offset, over fixed row blocks
        fglm::apply_X_streamed(X, beta, offset, eta);
    }
    
    virtual void update_z() override
    {
        if(firth_ && fglm::bounded_firth_predictors(fam_code)) {
            z=eta-offset;return; // Add scores directly, without dividing by tiny weights.
        }
        // z <- (eta - offset)[good] + (y - mu)[good]/mu.eta.val[good]
        fglm_par::parallel_blocks(nobs, fglm::default_chunk_rows(), [&](Eigen::Index r, Eigen::Index k) {
            z.segment(r, k) = (eta.segment(r, k) - offset.segment(r, k)).array() +
                (Y.segment(r, k) - mu.segment(r, k)).array() / mu_eta.segment(r, k).array();
        });
    }
    
    // TODO (note added 2026-12-22 from a comparison made for the sparsenal
    // package): consider observed-information weights for the step when the
    // link is not canonical. These are Fisher weights, so the iterations
    // converge linearly for such links. With pw the prior weight, the weight
    // of a Newton step is
    //   pw * [ mu'^2 / V + (mu - y) * (mu'' / V - mu'^2 V' / V^2) ],
    // which equals the Fisher weight for canonical links (for Gamma(log) it
    // is pw * y / mu). fglm::d2mu_deta2() in families.h already gives mu''.
    // Evidence: 1,200 random fits at tol = 1e-12 and maxit = 100. Median
    // iterations of the fits that converged, now and with Newton steps:
    //   cloglog 12 and 5, probit 7 and 4, Gamma(log) 13 and 6,
    //   Poisson(sqrt) 8 and 4.
    // The largest relative score at the reported solution was also smaller
    // (medians of 2e-8 to 3e-7 now, below 1e-10 with Newton steps in nearly
    // all of these fits). There was no clear gain for Poisson(identity) or
    // Gamma(identity).
    // Points to respect in an implementation:
    //  - The working response needs the same weight: z = eta - offset -
    //    (dl/deta) / w_obs, with dl/deta = pw * (mu - y) * mu' / V.
    //  - Observed weights can be negative (Gamma(identity), Gaussian(log),
    //    Gaussian(inverse)). Use the Fisher weights when any is not positive.
    //  - Standard errors and vcov() should still use the Fisher weights.
    //  - Poisson(sqrt) has constant Fisher weights and reuses its factor
    //    (constant_weights); Newton steps would give that up.
    virtual void update_w() override
    {
        if(firth_ && fglm::bounded_firth_predictors(fam_code)) {
            w=binomial_working.weight.array().sqrt();return;
        }
        // The sqrt-link derivative is floored near zero. In that exceptional
        // region Poisson working weights cease to be constant.
        if (fam_code == 9 && constant_weights &&
            ((weights.array() > 0) &&
             (eta.array().abs() < std::numeric_limits<double>::epsilon()/2)).any()) {
            constant_weights = false;
            factor_ready = false;
            if (prepared_info) {
                prepared_info = nullptr;
                if (!use_streaming) WX.resize(nobs,nvars);
            }
        }
        // w <- sqrt((weights[good] * mu.eta.val[good]^2)/variance(mu)[good]),
        // or the stable form of stable_weights() for the families that have
        // one (the same choice for every block)
        fglm_par::parallel_blocks(nobs, fglm::default_chunk_rows(), [&](Eigen::Index r, Eigen::Index k) {
            if (fam_code >= 0) {
                Eigen::Map<const Eigen::ArrayXd> m(mu.data() + r, k);
                Eigen::Map<const Eigen::ArrayXd> me(mu_eta.data() + r, k);
                Eigen::Map<const Eigen::ArrayXd> pw(weights.data() + r, k);
                Eigen::Map<Eigen::ArrayXd>       ww(w.data() + r, k);
                if (fglm::stable_weights(fam_code, fam_params, m, me, pw, ww))
                    return;
            }
            w.segment(r, k) = (weights.segment(r, k).array() * mu_eta.segment(r, k).array().square() /
                               var_mu.segment(r, k).array()).sqrt();
        });
    }
    
    virtual void update_dev_resids() override
    {
        devold = dev;
        double std_dev;
        if (firth_ && fglm::bounded_firth_predictors(fam_code)) {
            refresh_binomial_working();std_dev=binomial_working.deviance;
        } else if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> y(Y.data(), Y.size());
            Eigen::Map<const Eigen::ArrayXd> m(mu.data(), mu.size());
            Eigen::Map<const Eigen::ArrayXd> w(weights.data(), weights.size());
            std_dev = fglm::dev_resids_sum(fam_code, fam_params, y, m, w);
        } else {
            NumericVector dev_resids = dev_resids_fun(Y, mu, weights);
            std_dev = sum(dev_resids);
        }
        // Firth penalized deviance: dev* = -2 * (l(beta) + 0.5 * log|I(beta)|)
        //                                = std_dev - log|X'WX|.
        dev = firth_ ? (std_dev - log_det_XtWX_) : std_dev;
    }

    virtual void update_dev_resids_dont_update_old() override
    {
        double std_dev;
        if (firth_ && fglm::bounded_firth_predictors(fam_code)) {
            refresh_binomial_working();std_dev=binomial_working.deviance;
        } else if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> y(Y.data(), Y.size());
            Eigen::Map<const Eigen::ArrayXd> m(mu.data(), mu.size());
            Eigen::Map<const Eigen::ArrayXd> w(weights.data(), weights.size());
            std_dev = fglm::dev_resids_sum(fam_code, fam_params, y, m, w);
        } else {
            NumericVector dev_resids = dev_resids_fun(Y, mu, weights);
            std_dev = sum(dev_resids);
        }
        dev = firth_ ? (std_dev - log_det_XtWX_) : std_dev;
    }

    virtual void step_halve() override
    {
        firth_step_halved_ = true;
        ++halvings_;
        // take half step
        beta = 0.5 * (beta.array() + beta_prev.array());

        update_eta();

        update_mu();
    }

    // For Firth, the convergence check on penalized deviance has a one-step
    // lag in the log|X'WX| term (we form log|X'W_{k-1} X| inside solve_wls
    // before updating beta to beta_k).  That lag can satisfy |Δdev| < tol
    // before the penalized score reaches zero.  Override converged() to test
    // the coefficient change ||Δβ||_∞ instead, which is the convergence
    // criterion every reference Firth implementation (logistf, brglm) uses.
    bool failed() const override { return gamma_step_failed || firth_step_failed; }

    // Decrement-based convergence (GlmBase::solve) applies to maximum
    // likelihood fits; bias-reduced fits keep their coefficient-change rule.
    bool halving_exhausted_ = false;
    bool supports_decrement() const override { return !firth_; }
    bool halving_was_exhausted() const override { return halving_exhausted_; }
    bool fit_is_valid() override { return valideta_check() && validmu_check(); }
    bool can_reuse_factorization() override
    {
        return !firth_ && !prepared_info && get_rank() == nvars;
    }
    double fisher_decrement() override
    {
        if (firth_ || prepared_info || !(type == 2 || type == 3) ||
            XtWX_buf.rows() != nvars) return std::numeric_limits<double>::quiet_NaN();
        const VectorXd delta = beta - beta_prev;
        return delta.dot(XtWX_buf.selfadjointView<Lower>() * delta);
    }

    bool rows_valid(const VectorXd& e, const std::vector<int>& idx)
    {
        const int k = idx.size();
        if (fam_code >= 0) {
            Eigen::ArrayXd s(k), m(k);
            for (int j = 0; j < k; ++j) s[j] = e[idx[j]];
            if (!fglm::valideta(fam_code, fam_params, s)) return false;
            fglm::linkinv(fam_code, fam_params, s, m);
            return fglm::validmu(fam_code, fam_params, m);
        }
        NumericVector s(k);
        for (int j = 0; j < k; ++j) s[j] = e[idx[j]];
        if (!as<bool>(valideta(s))) return false;
        NumericVector m = linkinv(s);
        return as<bool>(validmu(m));
    }

    void apply_boundary_step(int iter) override
    {
        boundary_held = 0;
        // Maximum likelihood fits under the decrement rules, for families
        // with a bounded domain and a full-rank design, when the current eta
        // is X beta_prev + offset and valid. That holds after the first
        // iteration, and at the first iteration when the solver was started
        // from coefficients (a user-supplied start, or a warm start such as
        // each theta update of fastglm_nb()); it does not hold when the first
        // update is computed from the family's starting means.
        if (firth_ || conv_rule == 0 || !fglm::bounded_domain(fam_code) ||
            get_rank() < nvars || !beta.allFinite()) return;
        fglm::RowValidity valid = [this](const VectorXd& e, const std::vector<int>& idx) {
            return rows_valid(e, idx);
        };
        if (iter == 0) {
            if (!beta_prev.allFinite()) return;
            const VectorXd e0 = X * beta_prev + offset;
            const double scale = 1 + eta.cwiseAbs().maxCoeff();
            if (!((e0 - eta).cwiseAbs().maxCoeff() <= 1e-10 * scale)) return;
            std::vector<int> all(nobs);
            for (int i = 0; i < nobs; ++i) all[i] = i;
            if (!rows_valid(eta, all)) return;
        }
        // Row blocks of the design with the current working values (z and w
        // are at beta_prev, from this iteration's weighted least squares).
        const VectorXd off = offset;
        fglm::BlockSource blocks = [&](const fglm::BlockFn& fn, bool need_working) {
            const int B = 4096;
            for (int s0 = 0; s0 < nobs; s0 += B) {
                const int nb = std::min(B, nobs - s0);
                const VectorXd ob = off.segment(s0, nb);
                if (need_working) {
                    const VectorXd zb = z.segment(s0, nb), wb = w.segment(s0, nb);
                    fn(s0, X.middleRows(s0, nb), ob, &zb, &wb);
                } else fn(s0, X.middleRows(s0, nb), ob, nullptr, nullptr);
            }
        };
        VectorXd b = beta; int held = 0;
        if (fglm::boundary_step(blocks, nvars, beta_prev, b, valid, type == 2 || type == 3, held)) {
            beta = b; boundary_held = held;
        }
    }

    bool converged() override
    {
        if (firth_) {
            // A small change after a halved step is not evidence of a root of
            // the adjusted score: at the boundary of the valid region the
            // step is halved to nothing and the change is small wherever the
            // iteration stalls. Only an unhalved step counts.
            if (failed() || firth_step_limited || firth_step_halved_ ||
                (beta-beta_prev).cwiseAbs().maxCoeff() >= tol) return false;
            if (fam_code == fglm::FAM_GAMMA_LOG && gamma_adjustment.size() == nvars) {
                const double phi = compute_firth_phi();
                const VectorXd score = X.adjoint() *
                    (weights.array()*(Y.array()/mu.array()-1)).matrix() + phi*gamma_adjustment;
                return information_solve(score).cwiseAbs().maxCoeff() < tol;
            }
            return true;
        }
        return std::abs(dev - devold) / (0.1 + std::abs(dev)) < tol;
    }

    bool valideta_check()
    {
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> e(eta.data(), eta.size());
            return fglm::valideta(fam_code, fam_params, e);
        }
        return as<bool>(valideta(eta));
    }

    bool validmu_check()
    {
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> m(mu.data(), mu.size());
            return fglm::validmu(fam_code, fam_params, m);
        }
        return as<bool>(validmu(mu));
    }

    // Solve the expected-information system without rebuilding its factor.
    VectorXd information_solve(const VectorXd& rhs)
    {
        if (prepared_info) return prepared_info->solve(rhs);
        if (type == 2) return Ch.solve(rhs);
        if (type == 3) return ChD.solve(rhs);
        if (type == 5) {
            VectorXd v = bSVD.matrixV().adjoint()*rhs;
            for (int j=0;j<v.size();++j)
                v[j] = j < rank ? v[j]/std::pow(bSVD.singularValues()[j],2) : 0;
            return bSVD.matrixV()*v;
        }
        MatrixXd R;
        if (type == 0) R = PQR.matrixQR().topLeftCorner(rank,rank).template triangularView<Upper>();
        else if (type == 1) R = QR.matrixQR().topLeftCorner(rank,rank).template triangularView<Upper>();
        else R = FPQR.matrixQR().topLeftCorner(rank,rank).template triangularView<Upper>();
        VectorXd b = (type == 0 || type == 4) ? VectorXd(Pmat.transpose()*rhs) : rhs;
        VectorXd first = R.transpose().triangularView<Lower>().solve(b.head(rank));
        VectorXd result = VectorXd::Zero(nvars);
        result.head(rank) = R.triangularView<Upper>().solve(first);
        return (type == 0 || type == 4) ? VectorXd(Pmat*result) : result;
    }

    VectorXd information_diagonal()
    {
        if (prepared_info) return prepared_info->lower.array().square().rowwise().sum().matrix();
        if (type == 2) {
            MatrixXd lower = Ch.matrixL();
            return lower.array().square().rowwise().sum().matrix();
        }
        if (type == 3) return XtWX_buf.diagonal();
        if (type == 5) return bSVD.matrixV().array().square().matrix()*bSVD.singularValues().array().square().matrix();
        MatrixXd R;
        if (type == 0) R = PQR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>();
        else if (type == 1) R = QR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>();
        else R = FPQR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>();
        VectorXd d = R.array().square().colwise().sum().transpose().matrix();
        return (type == 0 || type == 4) ? VectorXd(Pmat*d) : d;
    }

    double information_quadratic(const VectorXd& delta)
    {
        if (prepared_info) return (prepared_info->lower.transpose()*delta).squaredNorm();
        if (type == 2) return (Ch.matrixL().transpose()*delta).squaredNorm();
        if (type == 3) return delta.dot(XtWX_buf.selfadjointView<Lower>()*delta);
        if (type == 5)
            return (bSVD.singularValues().array()*(bSVD.matrixV().adjoint()*delta).array()).square().sum();
        VectorXd d = (type == 0 || type == 4) ? VectorXd(Pmat.transpose()*delta) : delta;
        if (type == 0) return (PQR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>()*d).squaredNorm();
        if (type == 1) return (QR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>()*d).squaredNorm();
        return (FPQR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>()*d).squaredNorm();
    }

    virtual void run_step_halving(int &iterr) override
    {
        firth_step_limited=false;
        firth_step_halved_=false;
        halving_exhausted_=false;
        if(firth_ && fglm::bounded_firth_predictors(fam_code)) {
            const VectorXd delta=beta-beta_prev;
            const VectorXd change=X*delta;
            const double fraction=fglm::firth_predictor_step_fraction(change,weights);
            if(!delta.allFinite() || !std::isfinite(fraction)) {
                firth_step_failed=true;beta=beta_prev;
                update_eta();update_mu();update_dev_resids_dont_update_old();return;
            }
            if(fraction<1) {
                beta=beta_prev+fraction*delta;
                firth_step_limited=true;++firth_step_reductions;
                update_eta();update_mu();update_dev_resids_dont_update_old();
            }
        }
        if (firth_ && fam_code == fglm::FAM_GAMMA_LOG && (iterr > 0 || gamma_initial_consistent) &&
            gamma_adjustment.size() == nvars) {
            // At fixed phi this objective has gradient -2 times the adjusted
            // coefficient score. Armijo decrease prevents large scoring
            // overshoots without imposing a joint penalized likelihood.
            const double quadratic = information_quadratic(beta-beta_prev);
            double fraction = 1;
            int halves = 0;
            while (true) {
                const double change = dev-devold -
                    2*gamma_step_phi*gamma_adjustment.dot(beta-beta_prev);
                const double rounding = 64*std::numeric_limits<double>::epsilon()*
                    (1+std::abs(dev)+std::abs(devold));
                if (std::isfinite(dev) && valideta_check() && validmu_check() &&
                    change <= -0.2*fraction*quadratic + rounding) break;
                if (++halves > 50) {
                    gamma_step_failed = true;
                    beta = beta_prev; update_eta(); update_mu();
                    update_dev_resids_dont_update_old();
                    break;
                }
                step_halve(); fraction *= 0.5;
                update_dev_resids_dont_update_old();
            }
            return;
        }
        // Firth: penalized dev is std_dev - log|X'WX| where the log-det term
        // is computed at the *previous* beta inside solve_wls_firth.  That
        // one-step lag can briefly inflate the penalized dev and trigger
        // spurious step halving that drags the iteration off the true MLE.
        // Only halve to recover from infinite dev / invalid (eta, mu); skip
        // the "increasing deviance" branch.
        const bool firth_skip_dev_halving = firth_;
        // check for non-finite deviance (Inf or NaN)
        if (!std::isfinite(dev))
        {
            int itrr = 0;
            while(!std::isfinite(dev))
            {
                ++itrr;
                if (itrr > maxit)
                {
                    halving_exhausted_ = true;
                    break;
                }

                step_halve();
                update_dev_resids_dont_update_old();
            }
        }

        // check for boundary violations
        if (!(valideta_check() && validmu_check()))
        {
            int itrr = 0;
            while(!(valideta_check() && validmu_check()))
            {
                ++itrr;
                if (itrr > maxit)
                {
                    halving_exhausted_ = true;
                    break;
                }
                
                //std::cout << "half step (boundary)!" << itrr << std::endl;
                
                step_halve();
                
            }
            
            update_dev_resids_dont_update_old();
        }
        
        
        // check for increasing deviance
        //std::abs(deviance - deviance_prev) / (0.1 + std::abs(deviance)) < tol_irls
        if (!firth_skip_dev_halving &&
            (dev - devold) / (0.1 + std::abs(dev)) >= tol &&
            (iterr > 0 || (start_consistent && conv_rule != 0)))
        {
            int itrr = 0;
            
            //std::cout << "dev:" << deviance << "dev prev:" << deviance_prev << std::endl;
            
            // Rule 0 (fastglm 0.1.4, glm2) halves until the deviance falls by
            // more than tol, which cannot happen within tol of the optimum;
            // the step is then halved to nothing and the deviance rule
            // reports convergence wherever that occurs. The decrement rules
            // halve only until the deviance does not increase, as in
            // Marschner (2011), and leave the convergence decision to the
            // decrement.
            const double rounding = 64*std::numeric_limits<double>::epsilon()*(1+std::abs(devold));
            while(conv_rule == 0 ? (dev - devold) / (0.1 + std::abs(dev)) >= -tol
                                 : !(dev <= devold + rounding))
            {
                ++itrr;
                if (itrr > maxit)
                {
                    halving_exhausted_ = true;
                    break;
                }
                
                //std::cout << "half step (increasing dev)!" << itrr << std::endl;
                
                step_halve();
                
                
                update_dev_resids_dont_update_old();
            }
        }
    }
    
    // Generalized Firth / AS_mean bias-reducing penalty for arbitrary GLM
    // families.  Supports all decomposition types on the dense path and
    // streaming (big.matrix) via lagged leverages.
    //
    // The AS_mean adjustment shifts the working response by
    //   ξ_i = φ · h_i · (d²μ/dη²)_i · V(μ_i) / (2 · pw_i · (dμ/dη)³_i)
    // where h_i is the leverage diagonal of the hat matrix.
    //
    // Dense path: exact leverages from the current iteration's decomposition.
    // Row-block path: leverages from A_prev = (X'WX)^{-1}, computed at the
    //   current weights in a separate pass over X.

    // Compute d²μ/dη² for all observations.
    void compute_d2mu(Eigen::ArrayXd &d2mu)
    {
        const double eps = std::numeric_limits<double>::epsilon();
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> e(eta.data(), eta.size());
            Eigen::Map<const Eigen::ArrayXd> m(mu.data(), mu.size());
            Eigen::Map<const Eigen::ArrayXd> d(mu_eta.data(), mu_eta.size());
            fglm::d2mu_deta2(fam_code, fam_params, e, m, d, d2mu);
        } else {
            const double h = std::pow(eps, 1.0 / 3.0);
            VectorXd eta_p = eta.array() + h;
            VectorXd eta_m = eta.array() - h;
            NumericVector dmu_p = mu_eta_fun(eta_p);
            NumericVector dmu_m = mu_eta_fun(eta_m);
            for (int i = 0; i < nobs; ++i)
                d2mu[i] = (dmu_p[i] - dmu_m[i]) / (2.0 * h);
        }
    }

    // Estimate the dispersion φ (1 for binomial/Poisson).
    double compute_firth_phi()
    {
        if(fglm::bounded_firth_predictors(fam_code)) return 1;
        Eigen::Map<const Eigen::ArrayXd> yy(Y.data(), Y.size());
        Eigen::Map<const Eigen::ArrayXd> mm(mu.data(), mu.size());
        Eigen::Map<const Eigen::ArrayXd> ww(weights.data(), weights.size());
        double d = fam_code >= 0 ? fglm::dev_resids_sum(fam_code, fam_params, yy, mm, ww)
            : Rcpp::sum(Rcpp::as<Rcpp::NumericVector>(dev_resids_fun(Y, mu, weights)));
        if (fam_code == 10 && prepared_info)
            return fglm::adjusted_dispersion(fam_code,d,weights,rank,&prepared_info->weight_groups);
        if (fam_code >= 10 && fam_code <= 12 && dispersion_weight_groups.empty())
            dispersion_weight_groups = fglm::gamma_weight_groups(weights);
        return fglm::adjusted_dispersion(fam_code, d, weights, rank,
                                         &dispersion_weight_groups);
    }

    // Compute ξ from h, d2mu, var_mu, mu_eta, weights, phi and form z* = z + ξ.
    void apply_firth_xi(const Eigen::Ref<const VectorXd> &h_lev, const Eigen::ArrayXd &d2mu,
                        double phi, VectorXd &zstar)
    {
        zstar = z;
        for (int i = 0; i < nobs; ++i) {
            if (weights[i] > 0 && w[i] != 0 && mu_eta[i] != 0)
                zstar[i] += phi * h_lev[i] * (d2mu[i] / mu_eta[i]) / (2 * w[i] * w[i]);
        }
    }

    // Compute leverages from the current decomposition (dense path).
    void compute_leverages_dense(VectorXd &h_out)
    {
        if(fglm::bounded_firth_predictors(fam_code) &&
            (type==0 || type==1 || type==4 || type==5)) {
            // Form row quadratic forms before applying tiny working weights.
            // Householder Q (or SVD U) has absolute roundoff in saturated rows;
            // dividing that roundoff by a tiny weight corrupts the adjustment.
            MatrixXd basis;
            if(type==5) {
                VectorXd inverse=bSVD.singularValues();
                const double cutoff=inverse.maxCoeff()*threshold();
                for(int j=0;j<inverse.size();++j) inverse[j]=inverse[j]>cutoff ? 1/inverse[j] : 0;
                basis=X*bSVD.matrixV()*inverse.asDiagonal();
            } else {
                MatrixXd R;
                if(type==0) R=PQR.matrixQR().topLeftCorner(rank,rank);
                else if(type==1) R=QR.matrixQR().topLeftCorner(rank,rank);
                else R=FPQR.matrixQR().topLeftCorner(rank,rank);
                MatrixXd design=type==1 ? MatrixXd(X) : MatrixXd(X*Pmat);
                MatrixXd rhs=design.leftCols(rank).transpose();
                basis=R.transpose().triangularView<Lower>().solve(rhs).transpose();
            }
            h_out=(basis.rowwise().squaredNorm().array()*w.array().square()).matrix();
            return;
        }
        if (type == 2) {
            // LLT: h_i = ||L^{-1} (WX_i)'||^2
            MatrixXd V = WX.transpose();
            Ch.matrixL().solveInPlace(V);
            h_out = V.colwise().squaredNorm();
        } else if (type == 3) {
            // LDLT: h_i from (LD^{1/2})^{-1}
            MatrixXd inv = ChD.solve(MatrixXd::Identity(nvars, nvars));
            h_out.resize(nobs);
            for (int i = 0; i < nobs; ++i) {
                auto wx_i = WX.row(i);
                h_out[i] = wx_i * inv * wx_i.transpose();
            }
        } else if (type == 5) {
            // SVD of WX = USV': h_i = ||U_i||^2
            h_out = bSVD.matrixU().rowwise().squaredNorm();
        } else {
            // QR methods (0, 1, 4): h_i from Q.
            // Compute Q explicitly as Q * I_rank (n x rank).
            MatrixXd Q;
            int r = nvars;
            if (type == 0) {
                r = PQR.rank();
                Q = PQR.householderQ() * MatrixXd::Identity(nobs, r);
            } else if (type == 1) {
                Q = QR.householderQ() * MatrixXd::Identity(nobs, r);
            } else { // type == 4
                r = FPQR.rank();
                Q = FPQR.matrixQ() * MatrixXd::Identity(nobs, r);
            }
            h_out = Q.rowwise().squaredNorm();
        }
    }

    // Compute log|X'WX| from the current decomposition.
    void compute_log_det_XtWX()
    {
        double ld = 0.0;
        if (type == 2) {
            const MatrixXd &Lstore = Ch.matrixLLT();
            for (int j = 0; j < Lstore.cols(); ++j) ld += std::log(Lstore(j, j));
            log_det_XtWX_ = 2.0 * ld;
        } else if (type == 3) {
            Eigen::VectorXd D = ChD.vectorD();
            for (int j = 0; j < D.size(); ++j) ld += std::log(std::abs(D[j]));
            log_det_XtWX_ = ld;
        } else if (type == 5) {
            Eigen::ArrayXd s = bSVD.singularValues().array();
            for (int j = 0; j < s.size(); ++j) ld += std::log(s[j]);
            log_det_XtWX_ = 2.0 * ld;
        } else {
            // QR methods: |X'WX| = |R'R| = |R|^2, log|R| = sum(log|R_jj|)
            MatrixXd R;
            if (type == 0)      R = PQR.matrixQR().topRows(nvars);
            else if (type == 1) R = QR.matrixQR().topRows(nvars);
            else                R = FPQR.matrixQR().topRows(nvars);
            for (int j = 0; j < nvars; ++j) ld += std::log(std::abs(R(j, j)));
            log_det_XtWX_ = 2.0 * ld;
        }
    }

    // Update A_prev = (X'WX)^{-1} from current decomposition.
    void update_A_prev()
    {
        MatrixXd I_p = MatrixXd::Identity(nvars, nvars);
        if (type == 2)      A_prev = Ch.solve(I_p);
        else if (type == 3) A_prev = ChD.solve(I_p);
        else if (type == 5) {
            const MatrixXd &V = bSVD.matrixV();
            Eigen::ArrayXd s = bSVD.singularValues().array();
            Eigen::ArrayXd dinv2(s.size());
            for (int j = 0; j < s.size(); ++j) dinv2[j] = 1.0 / (s[j] * s[j]);
            A_prev.noalias() = V * dinv2.matrix().asDiagonal() * V.adjoint();
        } else {
            // QR methods: (X'WX)^{-1} = R^{-1} R'^{-1} (or with permutation)
            if (type == 0) {
                MatrixXd Ri = PQR.matrixQR().topRows(nvars)
                    .triangularView<Upper>().solve(I_p);
                MatrixXd PRi = Pmat * Ri;
                A_prev.noalias() = PRi * PRi.transpose();
            } else if (type == 1) {
                MatrixXd Ri = QR.matrixQR().topRows(nvars)
                    .triangularView<Upper>().solve(I_p);
                A_prev.noalias() = Ri * Ri.transpose();
            } else { // type == 4
                MatrixXd Ri = FPQR.matrixQR().topRows(nvars)
                    .triangularView<Upper>().solve(I_p);
                MatrixXd PRi = Pmat * Ri;
                A_prev.noalias() = PRi * PRi.transpose();
            }
        }
        A_prev_available = true;
    }

    void solve_wls_firth()
    {
        beta_prev = beta;

        double phi = compute_firth_phi();
        gamma_step_phi = phi;
        if (fam_code == fglm::FAM_GAMMA_LOG && prepared_info && gamma_adjustment.size() == 0)
            gamma_adjustment = prepared_info->adjustment;

        if (prepared_info && (fam_code == 0 || fam_code == 10)) {
            Xtwz_buf.noalias() = X.adjoint() * (w.array().square() * z.array()).matrix();
            if (fam_code == 10) Xtwz_buf.noalias() += phi * prepared_info->adjustment;
            beta = prepared_info->solve(Xtwz_buf);
            log_det_XtWX_ = prepared_info->logdet;
            return;
        }
        Eigen::ArrayXd d2mu(nobs);
        compute_d2mu(d2mu);

        if (prepared_info) {
            VectorXd zstar;
            apply_firth_xi(prepared_info->leverage, d2mu, phi, zstar);
            Xtwz_buf.noalias() = X.adjoint() *
                (w.array().square() * zstar.array()).matrix();
            beta = prepared_info->solve(Xtwz_buf);
            log_det_XtWX_ = prepared_info->logdet;
            return;
        }

        // --- Streaming path (big.matrix + Cholesky) ---
        if (use_streaming) {
            // The information is factorized before the leverages are computed,
            // so that they belong to the current weights (see glm_sparse.h).
            const bool bounded=fglm::bounded_firth_predictors(fam_code);
            const bool current_information=!constant_weights;
            if ((fam_code != fglm::FAM_GAUSSIAN_IDENTITY && !A_prev_available) || current_information) {
                fglm::accumulate_xtwx_streamed(X, w, XtWX_buf, -1, &block_pool);
                if (type == 2) {
                    Ch.compute(XtWX_buf.selfadjointView<Lower>());
                    if (Ch.info() != Eigen::Success || Ch.rcond() < 1e-12)
                        Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
                } else {
                    ChD.compute(XtWX_buf.selfadjointView<Lower>());
                    if (fglm::ldlt_unusable(ChD))
                        Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
                }
                compute_log_det_XtWX(); update_A_prev(); factor_ready = true;
            }
            const bool reuse_factor = (constant_weights || current_information) && factor_ready;
            if (!A_prev_available || fam_code == fglm::FAM_GAUSSIAN_IDENTITY) {
                if (!reuse_factor) fglm::accumulate_xtwx_streamed(X, w, XtWX_buf, -1, &block_pool);
                fglm::accumulate_xtwz_streamed(X, w, z, Xtwz_buf, -1, &block_pool);
            } else {
                fglm::accumulate_firth_streamed(
                    X, w, z, Eigen::Map<const Eigen::VectorXd>(d2mu.data(), nobs),
                    var_mu, mu_eta, weights, phi, A_prev, XtWX_buf, Xtwz_buf,
                    -1, !reuse_factor,
                    fam_code == fglm::FAM_GAMMA_LOG ? &streaming_gamma_adjustment : nullptr,
                    bounded ? &binomial_working.score : nullptr,
                    bounded ? &binomial_working.ratio : nullptr, &block_pool);
            }
            if (type == 2) {
                if (!reuse_factor) {
                    Ch.compute(XtWX_buf.selfadjointView<Lower>());
                    if (Ch.info() != Eigen::Success || Ch.rcond() < 1e-12)
                        Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
                }
                beta = Ch.solve(Xtwz_buf);
            } else {
                if (!reuse_factor) {
                    ChD.compute(XtWX_buf.selfadjointView<Lower>());
                    if (fglm::ldlt_unusable(ChD))
                        Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
                    Dplus(ChD.vectorD());
                }
                beta = ChD.solve(Xtwz_buf);
            }
            if (!reuse_factor) {
                compute_log_det_XtWX();
                update_A_prev();
            }
            factor_ready = true;
            rank = nvars;
            if (fam_code == fglm::FAM_GAMMA_LOG && streaming_gamma_adjustment.size() == nvars)
                gamma_adjustment = streaming_gamma_adjustment;
            return;
        }

        // --- Dense path: exact leverages from current decomposition ---
        bool reuse_factor = constant_weights && factor_ready;
        if (!reuse_factor) {
            form_WX();

            // Decompose
            if (type == 0) {
                PQR.compute(WX);
                Pmat = PQR.colsPermutation();
                rank = PQR.rank();
            } else if (type == 1) {
                QR.compute(WX);
                if ((QR.matrixQR().topLeftCorner(nvars, nvars).diagonal().array().abs() <=
                     WX.norm() * threshold()).any())
                    Rcpp::stop("Unpivoted QR requires full rank; use method = 'qr'.");
                rank = nvars;
            } else if (type == 2) {
                update_XtWX();
                Ch.compute(XtWX_buf.selfadjointView<Lower>());
                    if (Ch.info() != Eigen::Success || Ch.rcond() < 1e-12)
                        Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
                rank = nvars;
            } else if (type == 3) {
                update_XtWX();
                ChD.compute(XtWX_buf.selfadjointView<Lower>());
                    if (fglm::ldlt_unusable(ChD))
                        Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
                Dplus(ChD.vectorD());
                rank = nvars;
            } else if (type == 4) {
                FPQR.compute(WX);
                Pmat = FPQR.colsPermutation();
                rank = FPQR.rank();
            } else if (type == 5) {
                compute_thin_svd(bSVD, WX);
                rank = bSVD.rank();
            }
            factor_ready = true;
        }

        // Compute leverages and Firth adjustment
        VectorXd h_lev;
        if (reuse_factor) h_lev = constant_leverages;
        else {
            compute_leverages_dense(h_lev);
            if (constant_weights) constant_leverages = h_lev;
        }

        if (fam_code == fglm::FAM_GAMMA_LOG && gamma_adjustment.size() == 0)
            gamma_adjustment.noalias() = 0.5 * X.adjoint() * h_lev;
        VectorXd zstar;
        if(fglm::bounded_firth_predictors(fam_code)) {
            // Form the weighted response directly. In an underflowed tail,
            // zero information contributes exactly zero, not QR roundoff * exp(eta).
            for(int i=0;i<nobs;++i) {
                if(w[i]>0) wz[i]=w[i]*z[i]+(binomial_working.score[i]+
                    .5*h_lev[i]*binomial_working.ratio[i])/w[i];
                else {
                    if(binomial_working.score[i]!=0)
                        Rcpp::stop("binomial working information underflow; use less extreme starting coefficients");
                    wz[i]=0;
                }
            }
        } else {
            apply_firth_xi(h_lev, d2mu, phi, zstar);
            wz.noalias() = w.cwiseProduct(zstar);
        }
        if (type == 0) {
            if (rank == nvars) {
                beta = PQR.solve(wz);
            } else {
                effects = PQR.householderQ().adjoint() * wz;
                beta.setZero();
                beta.head(rank) = PQR.matrixQR().topLeftCorner(rank, rank)
                    .triangularView<Upper>().solve(effects.head(rank));
                beta = Pmat * beta;
            }
        } else if (type == 1) {
            beta = QR.solve(wz);
        } else if (type == 2) {
            beta = Ch.solve(WX_adjoint_times(wz));
        } else if (type == 3) {
            beta = ChD.solve(WX_adjoint_times(wz));
        } else if (type == 4) {
            if (rank == nvars) {
                beta = FPQR.solve(wz);
            } else {
                effects = FPQR.matrixQ().adjoint() * wz;
                beta.setZero();
                beta.head(rank) = FPQR.matrixQR().topLeftCorner(rank, rank)
                    .triangularView<Upper>().solve(effects.head(rank));
                beta = Pmat * beta;
            }
        } else if (type == 5) {
            beta = bSVD.solve(wz);
        }

        compute_log_det_XtWX();
    }

    virtual void accumulate_normal_equations()
    {
        fglm::accumulate_xtwx_xtwz_fused(X, w, z, XtWX_buf, Xtwz_buf, block_buf, wz_block_buf, -1, &block_pool);
    }

    // much of solve_wls() comes directly
    // from the source code of the RcppEigen package
    virtual void solve_wls(int iter) override
    {
        if (firth_) { solve_wls_firth(); return; }
        //enum {ColPivQR_t = 0, QR_t, LLT_t, LDLT_t, SVD_t, SymmEigen_t, GESDD_t};

        beta_prev = beta;

        if (constant_weights && factor_ready && (type == 2 || type == 3)) {
            VectorXd rhs;
            fglm::accumulate_xtwz_streamed(X, w, z, rhs, -1, &block_pool);
            if (type == 2) beta = Ch.solve(rhs);
            else beta = ChD.solve(rhs);
            return;
        }
        factor_ready = true;

        // Cholesky methods (2 or 3), dense or big.matrix: never materialize
        // the n*p product W*X. Instead accumulate X'W^2 X and X'W^2 z
        // directly in row blocks (threaded, identical for every thread count).
        if (use_streaming) {
            accumulate_normal_equations();
            if (type == 2) {
                Ch.compute(XtWX_buf.selfadjointView<Lower>());
                if (Ch.info() != Eigen::Success || Ch.rcond() < 1e-12)
                    Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
                beta = Ch.solve(Xtwz_buf);
            } else if (type == 3) {
                ChD.compute(XtWX_buf.selfadjointView<Lower>());
                if (fglm::ldlt_unusable(ChD))
                    Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
                Dplus(ChD.vectorD());  // sets rank
                beta = ChD.solve(Xtwz_buf);
            }
            return;
        }

        // Pre-multiply once per iteration into pre-allocated buffers,
        // then feed them to every decomposition.  Both buffers are sized in
        // the constructor.
        form_WX();
        wz.noalias() = w.cwiseProduct(z);

        if (type == 0)
        {
            PQR.compute(WX); // decompose the model matrix
            Pmat = (PQR.colsPermutation());
            rank                               = PQR.rank();
            if (rank == nvars)
            {	// full rank case
                beta     = PQR.solve(wz);
            } else
            {
                Rinv = (PQR.matrixQR().topLeftCorner(rank, rank).
                                                      triangularView<Upper>().
                                                      solve(MatrixXd::Identity(rank, rank)));
                effects = PQR.householderQ().adjoint() * wz;
                beta.setZero();
                beta.head(rank)                 = Rinv * effects.head(rank);
                beta                            = Pmat * beta;

                // create fitted values from effects
                // (can't use X*m_coef if X is rank-deficient)
                effects.tail(nobs - rank).setZero();
            }
        } else if (type == 1)
        {
            QR.compute(WX);
            if ((QR.matrixQR().topLeftCorner(nvars, nvars).diagonal().array().abs() <=
                 WX.norm() * threshold()).any())
                Rcpp::stop("Unpivoted QR requires full rank; use method = 'qr'.");
            beta                     = QR.solve(wz);
        } else if (type == 2)
        {
            update_XtWX();
            Ch.compute(XtWX_buf.selfadjointView<Lower>());
                if (Ch.info() != Eigen::Success || Ch.rcond() < 1e-12)
                    Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
            beta            = Ch.solve(WX_adjoint_times(wz));
        } else if (type == 3)
        {
            update_XtWX();
            ChD.compute(XtWX_buf.selfadjointView<Lower>());
                if (fglm::ldlt_unusable(ChD))
                    Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
            Dplus(ChD.vectorD());	// to set the rank
            //FIXME: Check on the permutation in the LDLT and incorporate it in
            //the coefficients and the standard error computation.
            beta            = ChD.solve(WX_adjoint_times(wz));
        } else if (type == 4)
        {
            FPQR.compute(WX); // decompose the model matrix
            Pmat = (FPQR.colsPermutation());
            rank                               = FPQR.rank();
            if (rank == nvars)
            {	// full rank case
                beta     = FPQR.solve(wz);
            } else
            {
                Rinv = (FPQR.matrixQR().topLeftCorner(rank, rank).
                            triangularView<Upper>().
                            solve(MatrixXd::Identity(rank, rank)));
                effects = FPQR.matrixQ().adjoint() * wz;
                beta.setZero();
                beta.head(rank)                 = Rinv * effects.head(rank);
                beta                            = Pmat * beta;

                effects.tail(nobs - rank).setZero();
            }
        } else if (type == 5)
        {
            compute_thin_svd(bSVD, WX);
            rank                               = bSVD.rank();
            beta                               = bSVD.solve(wz);
            //FIXME: Check on the permutation in the LDLT and incorporate it in
            //the coefficients and the standard error computation.
        }
        // } else if (type == 4)
        // {
        // //     UDV.compute((w.asDiagonal() * X).jacobiSvd(ComputeThinU|ComputeThinV));
        // //     MatrixXd             VDi(UDV.matrixV() *
        // //         Dplus(UDV.singularValues().array()).matrix().asDiagonal());
        // //     beta                   = VDi * UDV.matrixU().adjoint() * (z.array() * w.array()).matrix();
        // //     //m_fitted                 = X * m_coef;
        // //     //m_se                     = VDi.rowwise().norm();
        // // } else if (type == 5)
        // // {
        //     eig.compute(XtWX().selfadjointView<Lower>());
        //     MatrixXd   VDi(eig.eigenvectors() *
        //         Dplus(eig.eigenvalues().array()).sqrt().matrix().asDiagonal());
        //     beta         = VDi * VDi.adjoint() * X.adjoint() * (z.array() * w.array()).matrix();
        //     //m_fitted       = X * m_coef;
        //     //m_se           = VDi.rowwise().norm();
        // }
        
    }
    
    void finalize_inference(int iter) override
    {
        if (prepared_info) {
            update_var_mu(); update_mu_eta(); update_w();
            if (prepared_info) {
                save_vcov();
                return;
            }
        }
        if (type != 2 && type != 3) {
            GlmBase<Eigen::VectorXd, Eigen::MatrixXd>::finalize_inference(iter);
            return;
        }

        // Cholesky requires full rank, so inference needs only the information
        // at the reported mean. A working response, coefficient solve, and
        // Firth leverage adjustment would be discarded at this point.
        update_var_mu();
        update_mu_eta();
        update_w();
        if (!(constant_weights && factor_ready)) {
            if (use_streaming) fglm::accumulate_xtwx_streamed(X, w, XtWX_buf, -1, &block_pool);
            else {
                form_WX();
                update_XtWX();
            }
            if (type == 2) {
                Ch.compute(XtWX_buf.selfadjointView<Lower>());
                if (Ch.info() != Eigen::Success || Ch.rcond() < 1e-12)
                    Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
            } else {
                ChD.compute(XtWX_buf.selfadjointView<Lower>());
                if (fglm::ldlt_unusable(ChD))
                    Rcpp::stop("Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
            }
        }
        if (firth_) {
            double previous_log_det = log_det_XtWX_;
            compute_log_det_XtWX();
            dev += previous_log_det - log_det_XtWX_;
        }
        save_vcov();
    }

    virtual void save_vcov() override
    {
        if (prepared_info) {
            vcov = prepared_info->covariance;
            return;
        }
        const double NaN = std::numeric_limits<double>::quiet_NaN();
        MatrixXd I_p = MatrixXd::Identity(nvars, nvars);

        if (type == 0)
        {
            if (rank == nvars)
            {
                MatrixXd RfullInv = PQR.matrixQR().topRows(nvars).
                    triangularView<Upper>().solve(I_p);
                MatrixXd PRinv = Pmat * RfullInv;
                vcov.noalias() = PRinv * PRinv.transpose();
            } else
            {
                Rinv = PQR.matrixQR().topLeftCorner(rank, rank).triangularView<Upper>().solve(MatrixXd::Identity(rank, rank));
                MatrixXd cov_red = Rinv * Rinv.transpose();
                MatrixXd cov_padded = MatrixXd::Zero(nvars, nvars);
                cov_padded.topLeftCorner(rank, rank) = cov_red;
                vcov.noalias() = Pmat * cov_padded * Pmat.transpose();
                for (int j = rank; j < nvars; ++j)
                {
                    int aliased = Pmat.indices()[j];
                    vcov.row(aliased).setConstant(NaN);
                    vcov.col(aliased).setConstant(NaN);
                }
            }
        } else if (type == 1)
        {
            MatrixXd RfullInv = QR.matrixQR().topRows(nvars).
                triangularView<Upper>().solve(I_p);
            vcov.noalias() = RfullInv * RfullInv.transpose();
        } else if (type == 2)
        {
            vcov = Ch.solve(I_p);
        } else if (type == 3)
        {
            vcov = ChD.solve(I_p);
        } else if (type == 4)
        {
            if (rank == nvars)
            {
                MatrixXd RfullInv = FPQR.matrixQR().topRows(nvars).
                    triangularView<Upper>().solve(I_p);
                MatrixXd PRinv = Pmat * RfullInv;
                vcov.noalias() = PRinv * PRinv.transpose();
            } else
            {
                Rinv = FPQR.matrixQR().topLeftCorner(rank, rank).triangularView<Upper>().solve(MatrixXd::Identity(rank, rank));
                MatrixXd cov_red = Rinv * Rinv.transpose();
                MatrixXd cov_padded = MatrixXd::Zero(nvars, nvars);
                cov_padded.topLeftCorner(rank, rank) = cov_red;
                vcov.noalias() = Pmat * cov_padded * Pmat.transpose();
                for (int j = rank; j < nvars; ++j)
                {
                    int aliased = Pmat.indices()[j];
                    vcov.row(aliased).setConstant(NaN);
                    vcov.col(aliased).setConstant(NaN);
                }
            }
        } else if (type == 5)
        {
            // (X' W^2 X)^{-1} = V D^{-2} V'  where WX = U D V'
            const MatrixXd &V = bSVD.matrixV();
            ArrayXd s = bSVD.singularValues().array();
            ArrayXd dinv2 = ArrayXd::Zero(s.size());
            double comp = (s.size() > 0 ? s.maxCoeff() : 0.0) * threshold();
            for (int j = 0; j < s.size(); ++j) dinv2[j] = (s[j] < comp) ? 0.0 : 1.0/(s[j]*s[j]);
            vcov.noalias() = V * dinv2.matrix().asDiagonal() * V.adjoint();
        }
    }

    virtual void save_se() override
    {

        if (type == 0)
        {
            if (rank == nvars) 
            {	// full rank case
                se       = Pmat * PQR.matrixQR().topRows(nvars).
                    triangularView<Upper>().solve(MatrixXd::Identity(nvars, nvars)).rowwise().norm();
                return;
            } else 
            {
                // create fitted values from effects
                // (can't use X*m_coef if X is rank-deficient)
                se.head(rank)                    = Rinv.rowwise().norm();
                se                               = Pmat * se;
                for (int j = rank; j < nvars; ++j) {
                    int aliased_idx = Pmat.indices()[j];
                    se[aliased_idx] = std::numeric_limits<double>::quiet_NaN();
                }
            }
        } else if (type == 1)
        {
            se                       = QR.matrixQR().topRows(nvars).
                triangularView<Upper>().solve(MatrixXd::Identity(nvars, nvars)).rowwise().norm();
        } else if (type == 2)
        {
            se              = Ch.matrixL().solve(MatrixXd::Identity(nvars, nvars)).colwise().norm();
        } else if (type == 3)
        {
            se              = ChD.solve(MatrixXd::Identity(nvars, nvars)).diagonal().array().sqrt();
        } else if (type == 4)
        {
            if (rank == nvars) 
            {	// full rank case
                se       = Pmat * FPQR.matrixQR().topRows(nvars).
                triangularView<Upper>().solve(MatrixXd::Identity(nvars, nvars)).rowwise().norm();
                return;
            } else 
            {
                // create fitted values from effects
                // (can't use X*m_coef if X is rank-deficient)
                se.head(rank)                    = Rinv.rowwise().norm();
                se                               = Pmat * se;
                for (int j = rank; j < nvars; ++j) {
                    int aliased_idx = Pmat.indices()[j];
                    se[aliased_idx] = std::numeric_limits<double>::quiet_NaN();
                }
            }
        } else if (type == 5)
        {
            // SE_i = sqrt((X' W^2 X)^{-1}_{ii}) = ||V_i row||_{D^{-1}}
            const MatrixXd &V = bSVD.matrixV();
            ArrayXd s = bSVD.singularValues().array();
            ArrayXd dinv = ArrayXd::Zero(s.size());
            double comp = (s.size() > 0 ? s.maxCoeff() : 0.0) * threshold();
            for (int j = 0; j < s.size(); ++j) dinv[j] = (s[j] < comp) ? 0.0 : 1.0/s[j];
            MatrixXd VDinv = V * dinv.matrix().asDiagonal();
            se = VDinv.rowwise().norm();
        }

    }
    


public:
    glm(const Eigen::Ref<const MatrixXd> &X_,
        const Map<VectorXd> &Y_,
        const Map<VectorXd> &weights_,
        const Map<VectorXd> &offset_,
        Function &variance_fun_,
        Function &mu_eta_fun_,
        Function &linkinv_,
        Function &dev_resids_fun_,
        Function &valideta_,
        Function &validmu_,
        double tol_ = 1e-6,
        int maxit_ = 100,
        int type_ = 1,
        bool is_big_matrix_ = false,
        int fam_code_ = -1,
        const fglm::FamilyParams &fam_params_ = fglm::FamilyParams(),
        bool firth_flag = false,
        const PreparedGlmInfo* prepared_ = nullptr) :
    GlmBase<Eigen::VectorXd, Eigen::MatrixXd>(Y_.size(), X_.cols(),
                                                     tol_, maxit_),
                                                     X(X_),
                                                     Y(Y_),
                                                     weights(weights_),
                                                     offset(offset_),
                                                     variance_fun(variance_fun_),
                                                     mu_eta_fun(mu_eta_fun_),
                                                     linkinv(linkinv_),
                                                     dev_resids_fun(dev_resids_fun_),
                                                     valideta(valideta_),
                                                     validmu(validmu_),
                                                     tol(tol_),
                                                     maxit(maxit_),
                                                     type(type_),
                                                     is_big_matrix(is_big_matrix_),
                                                     fam_code(fam_code_),
                                                     fam_params(fam_params_),
                                                     firth_(firth_flag),
                                                     log_det_XtWX_(0.0),
                                                     A_prev(X_.cols(), X_.cols()),
                                                     A_prev_available(false),
                                                     WX( (prepared_ || blocked_normal_equations(type_, is_big_matrix_, firth_flag)) ? 0 : X_.rows(),
                                                         (prepared_ || blocked_normal_equations(type_, is_big_matrix_, firth_flag)) ? 0 : X_.cols()),
                                                     wz( blocked_normal_equations(type_, is_big_matrix_, firth_flag) ? 0 : X_.rows()),
                                                     XtWX_buf(X_.cols(), X_.cols()),
                                                     Xtwz_buf(X_.cols()),
                                                     use_streaming(blocked_normal_equations(type_, is_big_matrix_, firth_flag)),
                                                     constant_weights(fam_code_ == 0 || fam_code_ == 9 || fam_code_ == 10),
                                                     prepared_info(prepared_)
                                                     {}
    
    
    // must set params to starting vals
    // Fisher decrement sum_i (w_i x_i' delta)^2 of the IRLS update the
    // solver would take next from the current beta (including the boundary
    // step), without taking it. At an interior point this equals g' I^{-1} g;
    // at a boundary optimum, where the score is not zero, it is the
    // decrement of the constrained step and tends to zero. Requires eta and
    // mu at the current beta; beta and eta are restored.
    double trial_decrement()
    {
        const VectorXd b0 = beta, e0 = eta;
        update_var_mu(); update_mu_eta(); update_z(); update_w();
        solve_wls(1);
        apply_boundary_step(1);
        double lam = std::numeric_limits<double>::infinity();
        if (beta.allFinite()) {
            const VectorXd d = X * (beta - b0);
            lam = (w.array() * d.array()).square().sum();
        }
        beta = b0; beta_prev = b0; eta = e0; boundary_held = 0;
        return lam;
    }

    bool predictor_matches_start() const
    {
        // Without user-supplied starting coefficients the predictor comes from
        // the starting means, and the first row almost always settles it.
        const double scale = 1 + std::abs(eta[0]);
        const double first = X.row(0).dot(beta) + offset[0];
        if (!(std::abs(first - eta[0]) <= 1e-10 * scale)) return false;
        const VectorXd mapped = X * beta + offset;
        return (mapped - eta).cwiseAbs().maxCoeff() <=
            1e-10 * (1 + eta.cwiseAbs().maxCoeff());
    }

    void init_parms(const Map<VectorXd> & start_,
                    const Map<VectorXd> & mu_,
                    const Map<VectorXd> & eta_) override
    {
        beta = start_;
        eta = eta_;
        binomial_current=false;
        mu = mu_;
        if (firth_ && fam_code == fglm::FAM_GAMMA_LOG) {
            const Eigen::VectorXd mapped = X*beta + offset;
            gamma_initial_consistent = (mapped-eta).cwiseAbs().maxCoeff() <=
                16*std::numeric_limits<double>::epsilon()*(1+eta.cwiseAbs().maxCoeff());
        }
        //eta.array() += offset.array();
        
        //update_var_mu();
        
        //update_mu_eta();
        
        //update_mu();
        
        update_dev_resids();
        
        //update_z();
        
        //update_w();
        
        start_consistent = !firth_ && nobs > 0 && predictor_matches_start();
        rank = nvars;
    }
    
    virtual VectorXd get_beta() override
    {
        VectorXd out = beta;
        if (type == 0 || type == 4) {
            for (int j = rank; j < nvars; ++j)
                out[Pmat.indices()[j]] = NA_REAL;
        }
        return out;
    }

    virtual VectorXd get_weights()  override { return weights; }
    virtual int get_rank()          override { return rank; }

    // Allow the NB / hurdle / ZI drivers to update theta (and other
    // params-aware fields) between successive IRLS passes, without
    // reconstructing the solver.
    void set_fam_params(const fglm::FamilyParams &p)
    {
        fam_params = p;
        start_consistent = false;   // the stored deviance used the old values
    }

    // Penalized log-likelihood pieces, exposed so the Firth driver can
    // report them back to R.
    double get_log_det_XtWX() const { return log_det_XtWX_; }
    double get_bias_dispersion() { return compute_firth_phi(); }
    double get_binomial_deviance() {
        refresh_binomial_working();
        return binomial_working.deviance;
    }
    void append_bias_diagnostics(Rcpp::List& out, double phi, bool inference)
    {
        const std::string reason = firth_step_failed ? "nonfinite_scoring_step" : gamma_step_failed ? "step_halving_failed" :
            (conv ? "converged" : "iteration_limit");
        out["convergence.reason"] = reason;
        if(fglm::bounded_firth_predictors(fam_code)) {
            out["step.reductions"]=firth_step_reductions;out["stable.binomial"]=true;
        }
        if (!inference && !constant_weights) return;
        VectorXd score;
        if (fam_code == fglm::FAM_GAMMA_LOG && gamma_adjustment.size() == nvars) {
            score = X.adjoint()*(weights.array()*(Y.array()/mu.array()-1)/phi).matrix() + gamma_adjustment;
        } else if (fam_code == fglm::FAM_GAUSSIAN_IDENTITY) {
            score = X.adjoint()*(weights.array()*(Y.array()-mu.array())/phi).matrix();
        } else {
            if (!inference) { update_var_mu(); update_mu_eta(); update_w(); }
            VectorXd h;
            if (prepared_info) h = prepared_info->leverage;
            else if (constant_leverages.size() == nobs) h = constant_leverages;
            else if (use_streaming) {
                update_A_prev();
                h.resize(nobs);
                const int block = fglm::default_chunk_rows();
                for (int r=0;r<nobs;r+=block) {
                    int k=std::min(block,nobs-r);
                    MatrixXd xa = X.middleRows(r,k)*A_prev;
                    h.segment(r,k) = ((xa.array()*X.middleRows(r,k).array()).rowwise().sum()*
                        w.segment(r,k).array().square()).matrix();
                }
            } else compute_leverages_dense(h);
            ArrayXd d2mu(nobs); compute_d2mu(d2mu);
            VectorXd contribution = VectorXd::Zero(nobs);
            if(fglm::bounded_firth_predictors(fam_code)) {
                contribution=binomial_working.score;
                for(int i=0;i<nobs;++i) if(binomial_working.weight[i]>0)
                    contribution[i]+=.5*h[i]*binomial_working.ratio[i];
            } else for (int i=0;i<nobs;++i) if (weights[i] > 0 && mu_eta[i] != 0)
                contribution[i] = weights[i]*mu_eta[i]*(Y[i]-mu[i])/(phi*var_mu[i]) +
                    h[i]*d2mu[i]/(2*mu_eta[i]);
            score = X.adjoint()*contribution;
        }
        VectorXd information = information_diagonal()/phi;
        const double dev = Rcpp::as<double>(out["deviance"]);
        fglm::GammaDispersionTerms terms;
        if (fam_code >= 10 && fam_code <= 12) {
            if (dispersion_weight_groups.empty()) dispersion_weight_groups = fglm::gamma_weight_groups(weights);
            terms.add(dispersion_weight_groups,phi);
        }
        double ds, ds_scaled;
        fglm::dispersion_diagnostics(fam_code,dev,(weights.array()>0).count(),rank,phi,terms,ds,ds_scaled);
        fglm::append_adjusted_diagnostics(out,score,information,ds,ds_scaled,reason);
    }
    bool   get_firth()        const { return firth_; }

};




#endif // GLM_H
