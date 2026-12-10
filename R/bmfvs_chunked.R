#' Bayesian Model-Free Variable Screening for Very Large Numbers of Predictors
#'
#' Chunked version of [bmfvs()] for problems where the \eqn{n \times p}
#' predictor matrix, or the \eqn{S \times p} matrices of Bayes factors, do not
#' fit in memory. Predictors are read through `X_reader()` a block of columns
#' at a time; their Bayes factors are written to `bf_output_dir` and read back,
#' one file at a time, for empirical Bayes and the posterior probabilities.
#'
#' @details
#' The mixture model for `Y` (Stage 1) and the precision hyperparameters do
#' not depend on the predictors, so they are fitted once, exactly
#' as in [bmfvs()]. Bayes factors are then computed for each block of
#' `p_chunk` predictors and saved as `bf_<first>_<last>.rds` (a list with the
#' \eqn{S \times} block matrices `log_bf1` and `log_bf2`). A block whose file
#' already exists is skipped, so an interrupted run can be restarted. Each
#' empirical Bayes iteration and the final posterior probabilities stream over
#' the saved files, so at most one block of Bayes factors is held in memory.
#'
#' Use a separate `bf_output_dir` for every analysis. Saved blocks are only
#' valid for the Stage 1 fit that produced them: when restarting, pass the
#' `fit` element of the earlier run (or a saved Stage 1 fit) as `gibbs_fit`,
#' otherwise Stage 1 is refitted and new blocks are mixed with old ones.
#'
#' @param Y vector, matrix or data frame of responses.
#' @param y_types
#' @param X_reader a function which, given a vector of indices, returns the
#' corresponding columns of the \eqn{n \times p} matrix of predictors
#' @param p total number of predictors.
#' @param p_chunk how many predictors are read at a time.
#' @param bf_output_dir directory where Bayes factors will be stored.
#' @param n_iter number of iterations for the sampler in Stage 1.
#' @param n_burnin number of iterations to discard at the start of the sampler
#' in Stage 1.
#' @param k Number of mixture components. A single value fits that k; a
#'   vector selects among its values by WAIC; `NULL` (the default) runs the
#'   adaptive WAIC search of [select_k()] (start at `1:k_init`, extend by
#'   `k_step` while the best k is in the top window, up to `k_max`). Ignored
#'   when `gibbs_fit` is supplied.
#' @param k_init,k_step,k_max Settings of the adaptive search used when
#' `k=NULL`. See [select_k()] for more details.
#' @param alpha prior parameter for mixture weights. If `NULL` it is set to `k`.
#' @param prior_params prior parameters for kernel parameters.  If `NULL` defaults
#' are used so that the prior is weakly informative.
#' @param hyperparams scale hyperparameters to use
#' @param kappa if `empirical_bayes = FALSE` prior probabilities of
#' \eqn{(H_0, H_{11}, H_{12}, H_{13})}. Otherwise, it is the initial point used
#' for the estimation.
#' @param empirical_bayes logical. Should empirical Bayes be used to estimate
#' hypothesis probabilities?
#' @param verbose logical. Should the function print progress messages?
#' @param n_threads number of cores to be used in computations of Stage 2.
#' @param gibbs_fit previous fit obtained in Stage 1 in case of re-run.
#' @param backend which version to use. `cpp` (recommended) uses C++ and is faster,
#' while `r` is maintained mainly as a check of correctness.
#' @param sampler Stage-1 sampler for the mixture (see [select_k()]):
#'   `"nonreversible"` (default), `"marginal"` or `"conditional"`. Ignored
#'   when `gibbs_fit` is supplied.
#'
#' @returns An object of class `"bmfvs"`, a list with (among others):
#'
#' * `prob_null`: Posterior probabilities \eqn{P(H_{0j}|Y, X_j)}. Used for
#'  thresholding. For ranking we suggest using `log_odds_h1`, as these values
#'  can be numerically unstable for strong and very weak signals.
#' * `prob_h1`: \eqn{p \times 3} matrix of the posterior probabilities of the
#'  three alternatives (weights, kernel parameters, both).
#' * `kappa`: prior probabilities of \eqn{(H_0, H_{11}, H_{12}, H_{13})}, estimated
#' by empirical Bayes unless `empirical_bayes = FALSE`.
#' * `log_odds_h1`: Posterior log-odds (`1 - prob_null` in the logit scale)
#' * `rank`: rank of each predictor by decreasing `log_odds_h1` (1 = strongest evidence).
#' Use if the user wants to retain a fixed number of predictors.
#' * `eb_collapsed`: `TRUE` (with a warning) when empirical Bayes converges to
#' the \eqn{\kappa = (1, 0, 0, 0)} corner.
#' * `eb_log_mean_bf`: log of the three Bayes factors averaged over predictors
#' and posterior samples.
#' * `k`, `k_candidates`, `waic`, `fit`, `hyperparams`: Stage 1 and Stage 2 of
#' the method details.
#'
#' @export
#' @examples
#' NULL
bmfvs_chunked <- function(
  Y,
  y_types = NULL,
  X_reader,
  p,
  p_chunk,
  bf_output_dir,
  n_iter,
  n_burnin,
  k = NULL,
  k_init = 20L,
  k_step = 10L,
  k_max = NULL,
  alpha = NULL,
  prior_params = list(),
  hyperparams = list(),
  kappa = c(1 / 2, 1 / 6, 1 / 6, 1 / 6),
  empirical_bayes = TRUE,
  verbose = TRUE,
  n_threads = default_threads(),
  gibbs_fit = NULL,
  backend = c("cpp", "r"),
  sampler = c("nonreversible", "marginal", "conditional")
) {
  dir.create(bf_output_dir, recursive = TRUE, showWarnings = FALSE)
  backend <- match.arg(backend)
  sampler <- match.arg(sampler)
  # Stage 0: checks and response splitting ----------------------------------
  resp <- split_response(Y, y_types)
  Y_N <- resp$Y_N
  Y_C <- resp$Y_C
  Y_P <- resp$Y_P
  qN <- ncol(Y_N)
  qC <- ncol(Y_C)
  qP <- ncol(Y_P)
  n <- nrow(Y_N)

  # Defaults params merged and expanded
  prior_params <- expand_prior_params(prior_params, qN, qC, qP)
  hp <- utils::modifyList(
    list(
      tau_omega = NULL,
      tau_mu = NULL,
      tau_Sigma = NULL,
      tau_psi = NULL,
      tau_rho = NULL
    ),
    hyperparams
  )
  # Stage 1: Gibbs sampler of marginal posterior ----------------------------
  waic <- NULL
  k_candidates <- NULL
  if (!is.null(gibbs_fit)) {
    fit <- if (!is.null(gibbs_fit$fit)) gibbs_fit$fit else gibbs_fit
    k <- ncol(fit$w)
    if (verbose) {
      cat(
        "Stage 1: using supplied fit (k =",
        k,
        if (!is.null(attr(fit, "sampler"))) {
          paste0(", sampler = ", attr(fit, "sampler"))
        },
        ")...\n"
      )
    }
  } else if (is.null(k) || length(k) > 1) {
    if (verbose) {
      if (is.null(k)) {
        cat(
          "Stage 1: selecting k via adaptive WAIC search (start 1 ...",
          k_init,
          ", step",
          k_step,
          ", max",
          if (is.null(k_max)) paste0("min(n, 100) = ", min(n, 100)) else k_max,
          ", sampler =",
          sampler,
          ")...\n"
        )
      } else {
        cat(
          "Stage 1: selecting k via WAIC (candidates:",
          k,
          ", sampler =",
          sampler,
          ")...\n"
        )
      }
    }
    sel <- select_k_core(
      Y_N,
      Y_C,
      Y_P,
      k,
      n_iter,
      n_burnin,
      alpha,
      prior_params,
      sampler,
      verbose,
      k_init = k_init,
      k_step = k_step,
      k_max = k_max
    )
    k <- sel$k
    fit <- sel$fit
    waic <- sel$comparison
    k_candidates <- sel$k_candidates
  } else {
    if (verbose) {
      cat(
        "Stage 1:",
        sampler,
        "sampler (k =",
        k,
        ", qN =",
        qN,
        ", qC =",
        qC,
        ", qP =",
        qP,
        ", n_iter =",
        n_iter,
        ")...\n"
      )
    }
    fit <- fit_gibbs_mixed(
      Y_N,
      Y_C,
      Y_P,
      k,
      n_iter,
      n_burnin,
      alpha,
      prior_params,
      sampler
    )
  }

  # Stage 1.5: hyperparameter selection (per block, common fit) -------------
  if (is.null(hp$tau_omega)) {
    if (verbose) {
      cat("Hyperparameter selection: estimating tau_omega...\n")
    }
    hp$tau_omega <- select_tau_omega(fit$w)
  }
  if (qN > 0 && (is.null(hp$tau_mu) || is.null(hp$tau_Sigma))) {
    if (verbose) {
      cat("Hyperparameter selection: estimating (tau_mu, tau_Sigma)...\n")
    }
    tau_theta <- select_tau_gaussian(fit$mu, fit$Sigma)
    if (is.null(hp$tau_mu)) {
      hp$tau_mu <- tau_theta[1]
    }
    if (is.null(hp$tau_Sigma)) {
      hp$tau_Sigma <- tau_theta[2]
    }
  }
  if (qC > 0 && is.null(hp$tau_psi)) {
    if (verbose) {
      cat("Hyperparameter selection: estimating tau_psi...\n")
    }
    hp$tau_psi <- select_tau_multinomial(fit$psi)
  }
  if (qP > 0 && is.null(hp$tau_rho)) {
    if (verbose) {
      cat("Hyperparameter selection: estimating tau_rho...\n")
    }
    hp$tau_rho <- select_tau_poisson(fit$rho)
  }

  # Stage 2: compute log Bayes factors in chunks ---------------------------
  S <- nrow(fit$z)
  if (verbose) {
    cat("Stage 2: Bayes factors (p =", p, ", S =", S, ")...\n")
  }
  chunk_idx <- chunk_ranges(p, p_chunk) # list of index vectors
  w <- nchar(format(p, scientific = FALSE))
  for (chunk_id in seq_along(chunk_idx)) {
    idx <- chunk_idx[[chunk_id]]
    bf_file <- file.path(
      bf_output_dir,
      paste0(
        "bf_",
        formatC(idx[1], width = w, flag = "0"),
        "_",
        formatC(idx[length(idx)], width = w, flag = "0"),
        ".rds"
      )
    )
    if (file.exists(bf_file)) {
      if (verbose) {
        cat("  chunk", chunk_id, "/", length(chunk_idx), "exists, skipping\n")
      }
      next
    }

    if (verbose) {
      cat(
        "    Computing Bayes factors for chunk ",
        chunk_id,
        "/",
        length(chunk_idx),
        "\n"
      )
    }
    X_chunk <- X_reader(idx)
    X_chunk <- as.matrix(X_chunk)
    if (nrow(X_chunk) != n || ncol(X_chunk) != length(idx)) {
      stop(
        "X_reader returned ",
        nrow(X_chunk),
        " x ",
        ncol(X_chunk),
        " for chunk ",
        chunk_id,
        "; expected ",
        n,
        " x ",
        length(idx)
      )
    }
    if (anyNA(X_chunk) || any(X_chunk < 0) || any(X_chunk != floor(X_chunk))) {
      stop(
        "Chunk ",
        chunk_id,
        ": X must contain non-negative integers 0, ..., d_j - 1"
      )
    }
    bfs <- compute_log_bfs(
      fit,
      Y_N = if (qN > 0) Y_N else NULL,
      Y_C = if (qC > 0) Y_C else NULL,
      Y_P = if (qP > 0) Y_P else NULL,
      X = X_chunk,
      tau_omega = hp$tau_omega,
      tau_mu = hp$tau_mu,
      tau_Sigma = hp$tau_Sigma,
      tau_psi = hp$tau_psi,
      tau_rho = hp$tau_rho,
      backend = backend,
      n_threads = n_threads
    )

    saveRDS(bfs, bf_file, compress = FALSE)
    rm(bfs, X_chunk)
  }

  # Stage 2.5: empirical Bayes estimation of kappa --------------------------
  bf_files <- list.files(bf_output_dir, full.names = TRUE)
  if (empirical_bayes) {
    if (verbose) {
      cat("Empirical Bayes: estimating kappa...\n")
    }
    phi_sums <- function(log_kappa) {
      tot <- numeric(4)
      for (f in bf_files) {
        b <- readRDS(f)
        tot <- tot + eb_phi_sums_cpp(b$log_bf1, b$log_bf2, log_kappa)
      }
      tot
    }
    kappa <- kappa_fixed_point(phi_sums, N = S * p, kappa_init = kappa)
  }

  # Stage 3: compute posterior probabilities P(H0j) -------------------------
  if (verbose) {
    cat("Stage 3: P(H0j)...\n")
  }
  post <- vector("list", length(bf_files))
  lm <- matrix(NA_real_, 3, length(bf_files))
  for (i in seq_along(bf_files)) {
    b <- readRDS(bf_files[i])
    post[[i]] <- posterior_probs(b$log_bf1, b$log_bf2, kappa, backend = "cpp")
    lm[, i] <- log_mean_bf_cpp(b$log_bf1, b$log_bf2) +
      log(S * length(chunk_idx[[i]]))
  }
  eb_log_mean_bf <- apply(lm, 1, \(v) max(v) + log(sum(exp(v - max(v))))) -
    log(S * p)
  names(eb_log_mean_bf) <- c("H1_weights", "H1_kernel", "H1_both")
  eb_collapsed <- empirical_bayes && eb_corner(eb_log_mean_bf)

  prob_null <- unlist(lapply(post, `[[`, "prob_null"))
  log_odds_h1 <- unlist(lapply(post, `[[`, "log_odds_h1"))
  prob_h1 <- do.call(rbind, lapply(post, `[[`, "prob_h1"))
  rm(post)
  rank <- base::rank(-log_odds_h1, ties.method = "min")

  if (eb_collapsed) {
    warning(
      "Empirical Bayes is converging to kappa_0 = 1 (kappa = ",
      paste(signif(kappa, 3), collapse = ", "),
      "): the Bayes factors averaged over all predictors and posterior ",
      "samples are below 1 (log means ",
      paste(round(eb_log_mean_bf, 2), collapse = ", "),
      "), so the data give no overall evidence that any predictor is ",
      "associated with the response. Posterior null probabilities are close ",
      "to 1 and thresholding prob_null selects few or no predictors. `rank` ",
      "(from `log_odds_h1`) still orders the predictors by their evidence if ",
      "a fixed-size screened set is required, but no predictor is ",
      "individually supported by the data.",
      call. = FALSE
    )
  }

  if (verbose) {
    cat("Done.\n")
  }

  structure(
    list(
      prob_null = prob_null,
      prob_h1 = prob_h1,
      kappa = kappa,
      log_odds_h1 = log_odds_h1,
      rank = rank,
      eb_collapsed = eb_collapsed,
      eb_log_mean_bf = eb_log_mean_bf,
      hyperparams = hp,
      k = k,
      k_candidates = k_candidates,
      waic = waic,
      fit = fit,
      y_types = resp$y_types,
      y_levels = resp$y_levels
    ),
    class = "bmfvs"
  )
}

# Stage 2 helper
chunk_ranges <- function(p, p_chunk) {
  starts <- seq(1L, p, by = p_chunk)
  lapply(starts, function(s) s:min(s + p_chunk - 1L, p))
}
