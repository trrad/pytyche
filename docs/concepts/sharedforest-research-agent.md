---
title: "SharedForest Research Agent Output"
review-state: drafting
last-human-review: 2026-06-03
depends-on: []
owner: unowned
quadrant: concept
---

# SharedForest Research Agent Output

*Context: see [intended-use](intended-use.md) for the design-target framing every concept doc inherits.*

Date: 2026-03-02, Agent ID: a6aedecaef0add550

Raw output from the research agent analyzing Linero et al. SharedForest/GammaForest (github.com/theodds/SharedForestPaper).

---

I'll research the SharedForest implementation systematically. Let me start by exploring the repository structure and key source files.

---
**[Tool Result]**
# SharedForest R Package Directory Structure

Based on the GitHub repository content, here is the complete directory structure for the SharedForest package:

```
SharedForestPaper/
├── SharedForest/
│   ├── R/                    (directory)
│   ├── man/                  (directory)
│   ├── src/                  (directory)
│   ├── .Rbuildignore         (file)
│   ├── DESCRIPTION           (file)
│   ├── NAMESPACE             (file)
│   ├── Rplots.pdf            (file)
│   └── SharedForest.Rproj    (file)
├── GammaForest/              (directory)
├── .gitignore                (file)
├── LICENSE                   (file)
├── README.Rmd                (file)
├── README.md                 (file)
└── SharedForestPaper.Rproj   (file)
```

The primary package directory contains standard R package components including source code (R/), documentation (man/), C++ source files (src/), and project configuration files. The repository also includes a secondary GammaForest directory alongside the main package structure.

---
**[Tool Result]**
# SharedForestPaper Repository Structure

## Overall Organization

This is a research code repository accompanying a paper by Linero, Sinha, and Lipsitz on sharing tree topologies in BART (Bayesian Additive Regression Trees) models.

## Repository Structure

```
SharedForestPaper/
├── GammaForest/          [Package directory]
├── SharedForest/         [Package directory]
├── .gitignore
├── LICENSE              [MIT license]
├── README.Rmd           [Source documentation]
├── README.md            [Rendered documentation]
└── SharedForestPaper.Rproj
```

## Key Packages Included

**SharedForest Package:**
- Implements heteroskedastic normal/probit models for joint inference
- Fits models where responses and selection indicators share predictors
- Returns estimated mean functions, variance functions, and probability estimates

**GammaForest Package:**
- Implements gamma/probit models with shared tree topologies
- Supports zero-inflated gamma distributions
- Similar interface to SharedForest with modified hyperparameters

## Language Composition

- C++: 81.0%
- R: 17.9%
- C: 1.1%

## Installation & Prerequisites

Both packages require compilation and have been tested on macOS and Linux. The documentation references quantile normalization from an external SoftBART package for preprocessing predictors to the [0,1] interval.

---
**[Tool Result]**
# Files in SharedForest/src/ Directory

Based on the GitHub repository listing, here are all 16 files in the `SharedForest/src/` directory:

1. Makevars
2. Makevars.win
3. RcppExports.cpp
4. functions.cpp
5. functions.h
6. garbage.cpp
7. hypers.cpp
8. mcmc.cpp
9. modelspecific.cpp
10. node.cpp
11. nodefuncs.cpp
12. rcpparma_hello_world.cpp
13. recbart.cpp
14. recbart.h
15. slice.cpp
16. slice.h

These files appear to be C++ source code and header files, along with build configuration files (Makevars), supporting an R package for statistical modeling.

---
**[Tool Result]**
# GammaForest Package Structure

Based on the GitHub repository content, here's the complete directory structure for the GammaForest package:

## Main Directory Contents
- **R/** - R source code files
- **man/** - Documentation files
- **src/** - C/C++ source code files
- **.Rbuildignore** - Build configuration
- **DESCRIPTION** - Package metadata
- **GammaForest.Rproj** - RStudio project file
- **NAMESPACE** - Package namespace definitions

## Parent Repository Structure
The GammaForest folder is contained within the SharedForestPaper repository, which also includes:
- **SharedForest/** - Related package directory
- **.gitignore** - Git configuration
- **LICENSE** - License file
- **README.Rmd** and **README.md** - Documentation files
- **SharedForestPaper.Rproj** - Main project file

This appears to be an R package implementation, likely containing statistical methods related to forest analysis, with compiled C/C++ components in the src directory.

Now let me read the key C++ source files that implement the shared tree mechanism.

---
**[Tool Result]**
# Complete File Contents

Here is the entire file as provided:

```c
#ifndef FUNCTIONS_H
#define FUNCTIONS_H

#include <RcppArmadillo.h>

int sample_class(const arma::vec& probs);

int sample_class(int n);

double logit(double x);

double expit(double x);

double log_sum_exp(const arma::vec& x);


double rlgam(double shape);

arma::vec rdirichlet(const arma::vec& shape);

double alpha_to_rho(double alpha, double scale);

double rho_to_alpha(double rho, double scale);

double logpdf_beta(double x, double a, double b);

bool do_mh(double loglik_new, double loglik_old,
           double new_to_old, double old_to_new);

double randnt(double lower, double upper);

double randnt(double mu, double sigma, double lower, double upper);
#endif
```

This is a C++ header file that declares statistical functions for use with RcppArmadillo, which integrates R with the Armadillo linear algebra library. The declarations include sampling functions, transformations, probability density calculations, and Metropolis-Hastings utilities.

---
**[Tool Result]**
# Analysis of RECBART Header File

This C++ header file defines the core data structures and function declarations for RECBART, a Bayesian Additive Regression Trees implementation with extensions for survival analysis and random effects.

## Key Structures

**Hypers**: Contains hyperparameters for tree growth (alpha, gamma, beta), regression variance (tau parameters), classification (theta), and variable splitting probabilities with grouping support.

**MyData**: Holds input features (X, W matrices), response (Y), censoring indicators (delta), and fitted values (mu_hat, tau_hat, theta_hat). The constructor initializes latent variables Z using truncated normal sampling.

**Node**: Implements tree nodes with branching rules (var, val, limits) and leaf parameters (mu, tau, theta). Includes methods for topology modifications and sufficient statistics management.

**SuffStats**: Aggregates statistics needed for parameter updates, including sums, counts, and squared terms for both continuous and binary responses.

**Opts**: Configuration structure for MCMC settings—burn-in iterations, thinning, save frequency, and flags for updating splitting probabilities and alpha.

**Cluster**: Manages random effects through cluster assignments and variance components for hierarchical modeling.

## Function Categories

Tree operations handle node birth/death, rule changes, and forest initialization. MCMC functions perform Gibbs sampling iterations with optional splitting probability updates. Prediction functions generate estimates across single trees and forests for both regression and classification components. Random effects functions update cluster-specific parameters.

The header's opening comment emphasizes that extending this model requires coordinating changes across Hypers, MyData, LogLT calculations, parameter updates, and backfitting procedures—indicating this is a template-based framework for Bayesian tree ensembles.

---
**[Tool Result]**
# Complete File Contents

```cpp
#include "recbart.h"

using namespace Rcpp;
using namespace arma;

// [[Rcpp::export]]
List SharedBart(arma::mat& X,
                arma::vec& Y,
                arma::mat& W,
                arma::uvec& delta,
                arma::mat& X_test, 
                arma::mat& W_test,
                List hypers_,
                List opts_) {
  arma::uvec group = hypers_["group"];
  Hypers hypers(X, group, hypers_);
  Opts opts(opts_);

  MyData data(X,W,Y,delta,hypers.tau_0, hypers.theta_0);

  mat mu_hat = zeros<mat>(opts.num_save, X.n_rows);
  mat tau_hat = zeros<mat>(opts.num_save, X.n_rows);
  mat theta_hat = zeros<mat>(opts.num_save, W.n_rows);
  mat s = zeros<mat>(opts.num_save, hypers.num_groups);
  mat mu_hat_test = zeros<mat>(opts.num_save, X_test.n_rows);
  mat tau_hat_test = zeros<mat>(opts.num_save, X_test.n_rows);
  mat theta_hat_test = zeros<mat>(opts.num_save, W_test.n_rows);

  std::vector<Node*> forest = init_forest(hypers);

  for(int i = 0; i < opts.num_burn; i++) {
    if(i > opts.num_burn / 2) {
      IterateGibbsWithS(forest, data, opts);
    }
    else {
      IterateGibbsNoS(forest, data, opts);
    }
    UpdateZ(data);
    if(i % opts.num_print == 0) Rcout << "Finishing warmup " << i << "\t\t\r";
    // if(i % 100 == 0) Rcout << "Finishing warmup " << i << std::endl;
  }

  Rcout << std::endl;

  for(int i = 0; i < opts.num_save; i++) {
    for(int j = 0; j < opts.num_thin; j++) {
      IterateGibbsWithS(forest, data, opts);
      UpdateZ(data);
    }
    if(i % opts.num_print == 0) Rcout << "Finishing save " << i << "\t\t\r";
    // if(i % 100 == 0) Rcout << "Finishing save " << i << std::endl;
    mu_hat.row(i) = trans(data.mu_hat);
    tau_hat.row(i) = trans(data.tau_hat);
    theta_hat.row(i) = trans(data.theta_hat);
    s.row(i) = trans(hypers.s);
    mat mutau = predict_reg(forest, X_test);
    mu_hat_test.row(i) = trans(mutau.col(0));
    tau_hat_test.row(i) = trans(mutau.col(1)) * hypers.tau_0;
    theta_hat_test.row(i) = trans(predict_theta(forest, W_test)) + hypers.theta_0;
  }
  Rcout << std::endl;

  Rcout << "Number of leaves at final iterations:\n";
  for(int t = 0; t < hypers.num_trees; t++) {
    Rcout << leaves(forest[t]).size() << " ";
    if((t + 1) % 10 == 0) Rcout << "\n";
  }

  List out;
  out["mu_hat"] = mu_hat;
  out["tau_hat"] = tau_hat;
  out["theta_hat"] = theta_hat;
  out["mu_hat_mean"] = mean(mu_hat, 0);
  out["theta_hat_mean"] = mean(theta_hat, 0);
  out["s"] = s;
  out["mu_hat_test"] = mu_hat_test;
  out["tau_hat_test"] = tau_hat_test;
  out["theta_hat_test"] = theta_hat_test;

  return out;
}

// [[Rcpp::export]]
List MixedBart(arma::mat& X,
               arma::vec& Y,
               arma::mat& W,
               arma::uvec& delta,
               arma::uvec& cluster,
               arma::uvec& clusterw,
               List hypers_,
               List opts_) {

  arma::uvec group = hypers_["group"];
  Hypers hypers(X, group, hypers_);
  Opts opts(opts_);
  MyData data(X,W,Y,delta,hypers.tau_0, hypers.theta_0);
  Cluster my_cluster(cluster-1, clusterw-1);

  mat mu_hat = zeros<mat>(opts.num_save, X.n_rows);
  mat tau_hat = zeros<mat>(opts.num_save, X.n_rows);
  mat theta_hat = zeros<mat>(opts.num_save, W.n_rows);
  mat s = zeros<mat>(opts.num_save, X.n_cols);
  // mat mu_hat_test = zeros<mat>(opts.num_save, X_test.n_rows);
  // mat theta_hat_test = zeros<mat>(opts.num_save, W_test.n_rows);
  vec sigma_V_mu = zeros<vec>(opts.num_save);
  vec sigma_V_theta = zeros<vec>(opts.num_save);
  vec a_V_tau = zeros<vec>(opts.num_save);
  mat V_mu = zeros<mat>(opts.num_save, my_cluster.V_mu.size());
  mat V_theta = zeros<mat>(opts.num_save, my_cluster.V_theta.size());
  mat V_tau = zeros<mat>(opts.num_save, my_cluster.V_tau.size());

  std::vector<Node*> forest = init_forest(hypers);

  for(int i = 0; i < opts.num_burn; i++) {
    if(i > opts.num_burn / 2) {
      IterateGibbsWithS(forest, data, opts);
    }
    else {
      IterateGibbsNoS(forest, data, opts);
    }
    UpdateZ(data);
    UpdateVmu(my_cluster, data);
    UpdateVtheta(my_cluster, data);
    UpdateVars(my_cluster, data);
    UpdateVtau(my_cluster, data);
    UpdateShape(my_cluster);
    if(i % opts.num_print == 0) Rcout << "Finishing warmup " << i << "\t\t\r";
    // if(i % 100 == 0) Rcout << "Finishing warmup " << i << std::endl;
  }

  Rcout << std::endl;

  for(int i = 0; i < opts.num_save; i++) {
    for(int j = 0; j < opts.num_thin; j++) {
      IterateGibbsWithS(forest, data, opts);
      UpdateZ(data);
      UpdateVmu(my_cluster, data);
      UpdateVtheta(my_cluster, data);
      UpdateVars(my_cluster, data);
      UpdateVtau(my_cluster, data);
      UpdateShape(my_cluster);
    }
    if(i % opts.num_print == 0) Rcout << "Finishing save " << i << "\t\t\r";
    // if(i % 100 == 0) Rcout << "Finishing save " << i << std::endl;
    mu_hat.row(i) = trans(data.mu_hat);
    tau_hat.row(i) = trans(data.tau_hat);
    theta_hat.row(i) = trans(data.theta_hat);
    s.row(i) = trans(hypers.s);
    // mat mutau = predict_reg(forest, X_test);
    // mu_hat_test.row(i) = trans(mutau.col(0));
    // theta_hat_test.row(i) = trans(predict_theta(forest, W_test)) + hypers.theta_0;
    sigma_V_mu(i) = my_cluster.sigma_V_mu;
    sigma_V_theta(i) = my_cluster.sigma_V_theta;
    V_mu.row(i) = trans(my_cluster.V_mu);
    V_theta.row(i) = trans(my_cluster.V_theta);
    V_tau.row(i) = trans(my_cluster.V_tau);
    a_V_tau(i) = my_cluster.a_V_tau;
  }
  Rcout << std::endl;

  Rcout << "Number of leaves at final iterations:\n";
  for(int t = 0; t < hypers.num_trees; t++) {
    Rcout << leaves(forest[t]).size() << " ";
    if((t + 1) % 10 == 0) Rcout << "\n";
  }

  List out;
  out["mu_hat"] = mu_hat;
  out["tau_hat"] = tau_hat;
  out["theta_hat"] = theta_hat;
  out["mu_hat_mean"] = mean(mu_hat, 0);
  out["theta_hat_mean"] = mean(theta_hat, 0);
  out["s"] = s;
  // out["mu_hat_test"] = mu_hat_test;
  // out["theta_hat_test"] = theta_hat_test;
  out["sigma_V_mu"] = sigma_V_mu;
  out["sigma_V_theta"] = sigma_V_theta;
  out["V_mu"] = V_mu;
  out["V_theta"] = V_theta;
  out["V_tau"] = V_tau;
  out["a_V_tau"] = a_V_tau;

  return out;
}

// // [[Rcpp::export]]
// List HBart(const arma::mat& X,
//            const arma::vec& Y,
//            List hypers_,
//            List opts_) {

//   arma::uvec group = hypers_["group"];
//   Hypers hypers(X, group, hypers_);
//   Opts opts(opts_);

// }

// // [[Rcpp::export]]
// List RegBart(arma::mat X,
//              arma::vec Y,
//              List hypers_,
//              List opts_) {
//   arma::uvec group = hypers_["group"];
//   Hypers hypers(X, group, hypers_);
//   Opts opts(opts_);

//   uvec delta = zeros<uvec>(Y.size());
//   MyData data(X, X, Y, delta, hypers.tau_0, hypers.theta_0);

//   mat mu_hat = zeros<mat>(opts.num_burn, X.n_rows);
//   mat tau_hat = zeros<mat>(opts.num_burn, X.n_rows);
//   vec tau_0  = zeros<vec>(opts.num_burn);

//   std::vector<Node*> forest = init_forest(hypers);

//   for(int i = 0; i < opts.num_burn; i++) {
//     IterateGibbsNoS(forest, data, opts);
//     mu_hat.row(i) = trans(data.mu_hat);
//     tau_hat.row(i) = trans(data.tau_hat);
//     tau_0(i) = forest[0]->hypers->tau_0;
//     if(i % 100 == 0) Rcout << "Finishing warmup " << i << std::endl;
//   }

//   Rcout << "Number of leaves at final iterations:\n";
//   for(int t = 0; t < hypers.num_trees; t++) {
//     Rcout << leaves(forest[t]).size() << " ";
//     if((t + 1) % 10 == 0) Rcout << "\n";
//   }

//   List out;
//   out["mu_hat"] = mu_hat;
//   out["tau_hat"] = tau_hat;
//   out["tau_0"] = tau_0;

//   return out;

// }
```

Good. Now let me get the core implementation files - `mcmc.cpp`, `node.cpp`, `nodefuncs.cpp`, and `modelspecific.cpp` which contain the critical shared-tree logic.

---
**[Tool Result]**
# Complete File Contents

```cpp
#include "recbart.h"

using namespace arma;
using namespace Rcpp;

Node::Node(Hypers* hypers) {
  is_leaf = true;
  is_root = true;
  left    = this;
  right   = this;
  parent  = this;

  var     = 0;
  val     = 0.0;
  lower   = 0.0;
  upper   = 1.0;
  depth   = 0;

  mu      = 0.0;
  tau     = 1.0;
  theta   = 0.0;

  this->hypers = hypers;
}

Node::Node(Node* parent) {
  is_leaf = true;
  is_root = false;
  this->parent = parent;
  left = this;
  right = this;

  var = 0;
  val = 0.0;
  lower = 0.0;
  upper = 1.0;
  depth = parent->depth + 1;
  mu = 0.0;
  tau = 1.0;
  theta = 0.0;

  hypers = parent->hypers;
}

void Node::GetLimits() {
  Node* y = this;
  lower = 0.0;
  upper = 1.0;
  bool my_bool = y->is_root ? false : true;
  while(my_bool) {
    bool is_left = y->is_left();
    y = y->parent;
    my_bool = y->is_root ? false : true;
    if(y->var == var) {
      my_bool = false;
      if(is_left) {
        upper = y->val;
        lower = y->lower;
      }
      else {
        upper = y->upper;
        lower = y->val;
      }
    }
  }
}

void Node::BirthLeaves() {
  if(is_leaf) {
    // Rcout << "\nMake left\n";
    left    = new Node(this);
    // Rcout << "Make left\n";
    right   = new Node(this);
    is_leaf = false;
    // Rcout << "Sample var\n";
    var     = hypers->SampleVar();
    // Rcout << "Get limits\n";
    GetLimits();
    // Rcout << "Sample val\n";
    val     = (upper - lower) * unif_rand() + lower;
  }
}

bool Node::is_left() {
  return (this == this->parent->left);
}

void Node::DeleteLeaves() {
  delete left;
  delete right;
  left = this;
  right = this;
  is_leaf = true;
}

Node::~Node() {
  if(!is_leaf) {
    delete left;
    delete right;
  }
}
```

---
**[Tool Result]**
# C++ BART Implementation Code Analysis

This C++ source file implements core functions for a Bayesian Additive Regression Trees (BART) algorithm using the Rcpp and Armadillo libraries.

## Key Functions

**Tree Structure Modifications:**
- `probability_node_birth()` - Returns probability of node expansion (1.0 for leaves, 0.5 otherwise)
- `birth_node()` - Selects a random leaf for expansion
- `death_node()` - Selects a non-grandparent branch for pruning
- `birth_death()` - Stochastically chooses between tree growth or reduction

**Birth-Death Operations:**
The `node_birth()` function implements a Metropolis-Hastings step that expands leaf nodes by calculating likelihood ratios and transition probabilities before accepting/rejecting changes.

The `node_death()` function removes child nodes through a similar MH framework, temporarily converting branches to leaves and handling memory cleanup upon acceptance.

**Decision Rule Changes:**
`change_decision_rule()` modifies split variables and thresholds at internal nodes, evaluating likelihood changes to determine acceptance.

**Hyperparameter Updates:**
`UpdateS()` samples from a Dirichlet distribution using log-gamma random variables with the log-sum-exp normalization trick, updating variable selection probabilities.

**Burn-in Phase:**
`do_burn_in()` executes warmup iterations, transitioning from fixed to adaptive hyperparameter sampling midway through.

---
**[Tool Result]**
# Complete File Contents

```cpp
#include "recbart.h"

using namespace arma;
using namespace Rcpp;

// double growth_prior(Node* node) {
//   return node->hypers->gamma * std::pow(1.0 + node->depth, -node->hypers->beta);
// }


double growth_prior(Node* node) {
  return node->hypers->gamma * std::pow(1.0 + depth(node), -node->hypers->beta);
}

int depth(Node* node) {
  return node->is_root ? 0 : 1 + depth(node->parent);
}

void leaves(Node* x, std::vector<Node*>& leafs) {
  if(x->is_leaf) {
    leafs.push_back(x);
  }
  else {
    leaves(x->left, leafs);
    leaves(x->right, leafs);
  }
}

std::vector<Node*> leaves(Node* x) {
  std::vector<Node*> leafs(0);
  leaves(x, leafs);
  return leafs;
}

std::vector<Node*> not_grand_branches(Node* tree) {
  std::vector<Node*> ngb(0);
  not_grand_branches(ngb, tree);
  return ngb;
}

void not_grand_branches(std::vector<Node*>& ngb, Node* node) {
  if(!node->is_leaf) {
    bool left_is_leaf = node->left->is_leaf;
    bool right_is_leaf = node->right->is_leaf;
    if(left_is_leaf && right_is_leaf) {
      ngb.push_back(node);
    }
    else {
      not_grand_branches(ngb, node->left);
      not_grand_branches(ngb, node->right);
    }
  }
}

Node* rand(std::vector<Node*> ngb) {

  int N = ngb.size();
  arma::vec p = ones<vec>(N) / ((double)(N));
  int i = sample_class(p);
  return ngb[i];
}


arma::uvec get_var_counts(std::vector<Node*>& forest, const Hypers& hypers) {
  arma::uvec counts = zeros<uvec>(hypers.num_groups);
  int num_tree = forest.size();
  for(int t = 0; t < num_tree; t++) {
    get_var_counts(counts, forest[t], hypers);
  }
  return counts;
}

void get_var_counts(arma::uvec& counts, Node* node, const Hypers& hypers) {
  if(!node->is_leaf) {
    int group_idx = hypers.group(node->var);
    counts(group_idx) = counts(group_idx) + 1;
    get_var_counts(counts, node->left, hypers);
    get_var_counts(counts, node->right, hypers);
  }
}

double forest_loglik(std::vector<Node*>& forest) {
  double out = 0.0;
  for(int t = 0; t < forest.size(); t++) {
    out += tree_loglik(forest[t]);
  }
  return out;
}

double tree_loglik(Node* node) {
  double out = 0.0;
  if(node->is_leaf) {
    out += log(1.0 - growth_prior(node));
  }
  else {
    out += log(growth_prior(node));
    out += tree_loglik(node->left);
    out += tree_loglik(node->right);
  }
  return out;
}

std::vector<Node*> init_forest(Hypers& hypers) {

  std::vector<Node*> forest(0);
  for(int t = 0; t < hypers.num_trees; t++) {
    Node* n = new Node(&hypers);
    forest.push_back(n);
  }
  return forest;
}
```

Now the most critical file - `modelspecific.cpp` - which should contain the likelihood calculations and sufficient statistics that define how shared trees work.

---
**[Tool Result]**
# Code Analysis

This C++ file contains implementations for a `Hypers` class, likely part of a Bayesian statistical modeling library (appears to be related to BART - Bayesian Additive Regression Trees).

## Key Components

**UpdateAlpha() method**: Uses slice sampling to update the alpha hyperparameter. It creates a `RhoLoglik` object, performs sampling on a transformed scale, then back-transforms the result.

**SampleVar() method**: Returns a randomly selected variable index by first sampling a group, then sampling a variable within that group.

**Constructor**: Initializes hyperparameters from an R list, sets up grouping structures, and creates a mapping between variable groups. Notable initialization includes `"sigma_mu_hat = pow(kappa, -0.5)"` and creating uniform prior weights across groups.

The code integrates Rcpp (R/C++ interface) and Armadillo (linear algebra library) for statistical computation within what appears to be an R package context.

---
**[Tool Result]**
# Complete File Contents

```cpp
#include "recbart.h"

using namespace arma;
using namespace Rcpp;

// arma::vec loglik_data(const arma::vec& Y,
//                       const arma::vec& rho,
//                       const Hypers& hypers) {

//   vec out = zeros<vec>(Y.size());
//   for(int i = 0; i < Y.size(); i++) {
//     out(i) = Y(i) * rho(i) - std::exp(rho(i)) - R::lgammafn(Y(i) + 1);
//   }
//   return out;
// }


void IterateGibbsNoS(std::vector<Node*>& forest,
                     MyData& data,
                     const Opts& opts) {

  TreeBackfit(forest, data, opts);
  forest[0]->hypers->UpdateTau(data);
  // UpdateSigmaParam(forest);

  Rcpp::checkUserInterrupt();
}

void IterateGibbsWithS(std::vector<Node*>& forest,
                       MyData& data,
                       const Opts& opts) {

  IterateGibbsNoS(forest, data, opts);
  if(opts.update_s) UpdateS(forest);
  if(opts.update_alpha) forest[0]->hypers->UpdateAlpha();

}

void TreeBackfit(std::vector<Node*>& forest,
                 MyData& data,
                 const Opts& opts) {

  double MH_BD = 0.7;
  Hypers* hypers = forest[0]->hypers;
  for(int t = 0; t < hypers->num_trees; t++) {
    BackFit(forest[t], data);
    if(forest[t]->is_leaf || unif_rand() < MH_BD) {
      birth_death(forest[t], data);
    }
    else {
      change_decision_rule(forest[t], data);
    }
    forest[t]->UpdateParams(data);
    Refit(forest[t], data);
  }
}

arma::mat predict_reg(Node* tree, MyData& data) {
  int N = data.X.n_rows;
  mat out = zeros<mat>(N, 2);
  for(int i = 0; i < N; i++) {
    rowvec x = data.X.row(i);
    out.row(i) = predict_reg(tree,x);
  }
  return out;
}

arma::mat predict_reg(Node* tree, arma::mat& X) {
  int N = X.n_rows;
  mat out = zeros<mat>(N, 2);
  for(int i = 0; i < N; i++) {
    rowvec x = X.row(i);
    out.row(i) = predict_reg(tree,x);
  }
  return out;
}

arma::rowvec predict_reg(Node* n, rowvec& x) {
  if(n->is_leaf) {
    rowvec out = zeros<rowvec>(2);
    out(0) = n->mu;
    out(1) = n->tau;
    return out;
  }
  if(x(n->var) <= n->val) {
    return predict_reg(n->left, x);
  }
  else {
    return predict_reg(n->right, x);
  }
}

arma::vec predict_theta(std::vector<Node*> forest, arma::mat& W) {
  int N = forest.size();
  vec out = zeros<vec>(W.n_rows);
  for(int n = 0 ; n < N; n++) {
    out = out + predict_theta(forest[n], W);
  }
  return out;
}

arma::mat predict_reg(std::vector<Node*> forest, arma::mat& X) {
  int N = forest.size();
  mat out = zeros<mat>(X.n_rows,2);
  out.col(1) = ones<vec>(X.n_rows);
  for(int n = 0 ; n < N; n++) {
    mat mutau = predict_reg(forest[n], X);
    out.col(0) = out.col(0) + mutau.col(0);
    out.col(1) = out.col(1) % mutau.col(1);
  }
  return out;
}

arma::vec predict_theta(Node* tree, arma::mat& W) {
  int N = W.n_rows;
  vec out = zeros<vec>(N);
  for(int i = 0; i < N; i++) {
    rowvec w = W.row(i);
    out(i) = predict_theta(tree,w);
  }
  return out;
}

arma::vec predict_theta(Node* tree, MyData& data) {
  int N = data.W.n_rows;
  vec out = zeros<vec>(N);
  for(int i = 0; i < N; i++) {
    rowvec w = data.W.row(i);
    out(i) = predict_theta(tree,w);
  }
  return out;
}

double predict_theta(Node* n, rowvec& w) {
  if(n->is_leaf) {
    return n->theta;
  }
  if(w(n->var) <= n->val) {
    return predict_theta(n->left, w);
  }
  else {
    return predict_theta(n->right,w);
  }
}

void BackFit(Node* tree, MyData& data) {
  mat mu_tau = predict_reg(tree, data);
  vec theta = predict_theta(tree, data);
  data.mu_hat = data.mu_hat - mu_tau.col(0);
  data.tau_hat = data.tau_hat / mu_tau.col(1);
  data.theta_hat = data.theta_hat - theta;
}

void Refit(Node* tree, MyData& data) {
  mat mu_tau = predict_reg(tree, data);
  vec theta = predict_theta(tree, data);
  data.mu_hat = data.mu_hat + mu_tau.col(0);
  data.tau_hat = data.tau_hat % mu_tau.col(1);
  data.theta_hat = data.theta_hat + theta;
}

void Node::UpdateParams(MyData& data) {
  
  UpdateSuffStat(data);
  std::vector<Node*> leafs = leaves(this);
  int num_leaves = leafs.size();
  double a = 1.0/pow(hypers->sigma_theta,2);
  for(int i = 0; i < num_leaves; i++) {
    Node* l      = leafs[i];
    if(l->ss.n > 0) {
      double w     = l->ss.sum_v;
      double Y_bar = l->ss.sum_v_Y / l->ss.sum_v;
      double SSE   = l->ss.sum_v_Y_sq - l->ss.sum_v * Y_bar * Y_bar;
      double kappa = hypers->kappa;
      
      double mu_up = l->ss.sum_v_Y / (w + kappa);
      double kappa_up = kappa + w;
      double a_up = hypers->a_tau + 0.5 * l->ss.n;
      double b_up = hypers->b_tau + 0.5 * SSE
        + 0.5 * kappa * w * Y_bar * Y_bar / (kappa + w);
      
      l->tau = R::rgamma(a_up, 1.0 / b_up);
      l->mu  = mu_up + norm_rand() / sqrt(l->tau * kappa_up);
    }
    else {
      l->tau = R::rgamma(hypers->a_tau, 1.0 / hypers->b_tau);
      l->mu = norm_rand() / sqrt(l->tau * hypers->kappa);
    }
    
    double theta_hat = l->ss.sum_Z / (l->ss.n_Z + a);
    double sigma_theta = pow(l->ss.n_Z + a, -0.5);
    l->theta = theta_hat + norm_rand() * sigma_theta;
    
  }
}

double Node::LogLT(const MyData& data) {

  UpdateSuffStat(data);
  std::vector<Node*> leafs = leaves(this);


  double out = 0.0;
  int num_leaves = leafs.size();
  double kappa = hypers->kappa;
  double a_tau = hypers->a_tau;
  double b_tau = hypers->b_tau;
  double a     = 1.0 / (hypers->sigma_theta * hypers->sigma_theta);

  for(int i = 0; i < num_leaves; i++) {

    // Define stuff
    Node* l = leafs[i];
    double w = l->ss.sum_v;
    double Y_bar = l->ss.sum_v_Y / l->ss.sum_v;
    double SSE = l->ss.sum_v_Y_sq - Y_bar * Y_bar * l->ss.sum_v;
    double sum_log_tau = l->ss.sum_log_v;
    double n = l->ss.n;
    double n_Z = l->ss.n_Z;
    double R_bar = l->ss.sum_Z / n_Z;
    double SSE_Z = l->ss.sum_Z_sq - n_Z * R_bar * R_bar;

    // Likelihood for regression
    if(n > 0.0) {
      out += 0.5 * sum_log_tau - n * M_LN_SQRT_2PI
        + 0.5 * std::log(kappa / (kappa + w)) + R::lgammafn(a_tau + 0.5 * n)
        - (a_tau + 0.5 * n)
        * std::log(b_tau + 0.5*SSE + 0.5*kappa*w*Y_bar*Y_bar / (kappa + w))
        + a_tau * log(b_tau) - R::lgammafn(a_tau);
    }

    // Likelihood for classification
    if(n_Z > 0.0) {
      out += 0.5 * log(a / (n_Z + a)) - n_Z * M_LN_SQRT_2PI
        - 0.5 * (SSE_Z + n_Z * a * R_bar * R_bar / (n_Z + a));
    }

  }
  return out;
}

void Node::UpdateSuffStat(const MyData& data) {
  ResetSuffStat();
  int N = data.X.n_rows;
  for(int i = 0; i < N; i++) {
    AddSuffStat(data, i);
  }
  int M = data.W.n_rows;
  for(int i = 0; i < M; i++) {
    AddSuffStatZ(data,i);
  }
}

void Node::AddSuffStat(const MyData& data, int i) {
  double Z = data.Y(i) - data.mu_hat(i);
  ss.sum_v   += data.tau_hat(i);
  ss.sum_v_Y += Z * data.tau_hat(i);
  ss.sum_v_Y_sq += Z * Z * data.tau_hat(i);
  ss.sum_log_v += std::log(data.tau_hat(i));
  ss.n += 1.0;

  if(!is_leaf) {
    double x = data.X(i,var);
    if(x <= val) {
      left->AddSuffStat(data,i);
    } else {
      right->AddSuffStat(data,i);
    }
  }
}

void Node::AddSuffStatZ(const MyData& data, int i) {
  double Z = data.Z(i) - data.theta_hat(i);
  ss.sum_Z += Z;
  ss.sum_Z_sq += Z * Z;
  ss.n_Z += 1.0;

  if(!is_leaf) {
    double w = data.W(i,var);
    if(w <= val) {
      left->AddSuffStatZ(data,i);
    } else {
      right->AddSuffStatZ(data,i);
    }
  }
}

void Node::ResetSuffStat() {
  ss.sum_v_Y    = 0.0;
  ss.sum_v_Y_sq = 0.0;
  ss.sum_v      = 0.0;
  ss.sum_log_v  = 0.0;
  ss.n          = 0.0;
  ss.sum_Z      = 0.0;
  ss.sum_Z_sq   = 0.0;
  ss.n_Z        = 0.0;
  if(!is_leaf) {
    left->ResetSuffStat();
    right->ResetSuffStat();
  }
}

double cauchy_jacobian(double tau, double sigma_hat) {
  double sigma = pow(tau, -0.5);
  int give_log = 1;

  double out = Rf_dcauchy(sigma, 0.0, sigma_hat, give_log);
  out = out - M_LN2 - 3.0 / 2.0 * log(tau);

  return out;

}

void Hypers::UpdateTau(MyData& data) {

  arma::vec res = data.Y - data.mu_hat;
  data.tau_hat = data.tau_hat / tau_0;

  double SSE = sum(data.tau_hat % res

Now let me get the mcmc.cpp for the birth/death MH step and the slice sampler, then look at the header file for the data structures and the R wrapper.

---
**[Tool Result]**
# Complete File Contents

```r
#' Create hyperparameter object for SoftBart
#'
#' Creates a list which holds all the hyperparameters for use with the softbart
#' command.
#'
#' @param X NxP matrix of training data covariates.
#' @param Y Nx1 vector of training data response.
#' @param group For each column of X, gives the associated group
#' @param alpha Positive constant controlling the sparsity level
#' @param beta Parameter penalizing tree depth in the branching process prior
#' @param gamma Parameter penalizing new nodes in the branching process prior
#' @param k Related to the signal-to-noise ratio, sigma_mu = 0.5 / (sqrt(num_tree) * k). BART defaults to k = 2.
#' @param sigma_hat A prior guess at the conditional variance of Y. If not provided, this is estimated empirically by linear regression.
#' @param shape Shape parameter for gating probabilities
#' @param width Bandwidth of gating probabilities
#' @param num_tree Number of trees in the ensemble
#' @param alpha_scale Scale of the prior for alpha; if not provided, defaults to P
#' @param alpha_shape_1 Shape parameter for prior on alpha; if not provided, defaults to 0.5
#' @param alpha_shape_2 Shape parameter for prior on alpha; if not provided, defaults to 1.0
#' @param num_tree_prob Parameter for geometric prior on number of tree
#'
#' @return Returns a list containing the function arguments.
Hypers <- function(X,Y,W,delta, group = NULL,
                   alpha = 1,
                   beta = 2,
                   gamma = 0.95,
                   num_tree = 50,
                   var_tau = 0.5,
                   k = 2, ## Determines kappa
                   k_theta = 2,
                   alpha_scale = NULL,
                   alpha_shape_1 = 0.5,
                   alpha_shape_2 = 1,
                   sigma_hat = NULL, ## Determines tau_0 and its prior scale
                   sigma_theta = NULL,
                   theta_0 = NULL,
                   shape = 1) {


  ## Preprocess stuff (in order they appear in args)
  Y <- scale(Y)

  if(is.null(group)) {
    group                          <- 1:ncol(X) - 1
  } else {
    group                          <- group - 1
  }

  obj <- function(x) {
    alpha <- x[1]
    beta <- x[2]
    mu <- digamma(alpha) - log(beta)
    sigma <- sqrt(trigamma(alpha))
    return(mu^2 + (sigma - sqrt(var_tau / num_tree))^2)
  }
  pars <- optim(c(1,1), obj)$par
  a_tau <- pars[1]
  b_tau <- pars[2]

  alpha_scale <- ifelse(is.null(alpha_scale), ncol(X), alpha_scale)
  sigma_hat <- ifelse(is.null(sigma_hat), GetSigma(X,Y), sigma_hat)
  theta_0   <- ifelse(is.null(theta_0), qnorm(mean(delta)), theta_0)

  ## MAKE OUTPUT AND RETURN IT

  out                                  <- list()

  out$alpha                            <- alpha
  out$beta                             <- beta
  out$gamma                            <- gamma
  out$num_tree                         <- num_tree
  out$a_tau                            <- a_tau
  out$b_tau                            <- b_tau
  out$kappa                            <- 1.0 / (3.0 / (k * sqrt(num_tree)))^2
  out$alpha_scale                      <- alpha_scale
  out$alpha_shape_1                    <- alpha_shape_1
  out$alpha_shape_2                    <- alpha_shape_2
  out$sigma_hat                        <- sigma_hat
  out$sigma_theta                      <- 3.0 / (k_theta * sqrt(num_tree))
  out$theta_0                          <- theta_0
  out$group                            <- group



  return(out)

}

#' MCMC options for SoftBart
#'
#' Creates a list which provides the parameters for running the Markov chain.
#'
#' @param num_burn Number of warmup iterations for the chain.
#' @param num_thin Thinning interval for the chain.
#' @param num_save The number of samples to collect; in total, num_burn + num_save * num_thin iterations are run
#' @param num_print Interval for how often to print the chain's progress
#' @param update_sigma_mu If true, sigma_mu/k are updated, with a half-Cauchy prior on sigma_mu centered at the initial guess
#' @param update_s If true, s is updated using the Dirichlet prior.
#' @param update_alpha If true, alpha is updated using a scaled beta prime prior
#' @param update_beta If true, beta is updated using a Normal(0,2^2) prior
#' @param update_gamma If true, gamma is updated using a Uniform(0.5, 1) prior
#' @param update_tau If true, tau is updated for each tree
#' @param update_tau_mean If true, the mean of tau is updated
#'
#' @return Returns a list containing the function arguments
Opts <- function(num_burn = 2500,
                 num_thin = 1,
                 num_save = 2500,
                 num_print = 100,
                 update_sigma_mu = TRUE,
                 update_s = TRUE,
                 update_alpha = TRUE) {
  out <- list()
  out$num_burn        <- num_burn
  out$num_thin        <- num_thin
  out$num_save        <- num_save
  out$num_print       <- num_print
  out$update_s        <- update_s
  out$update_alpha    <- update_alpha
  # out$update_num_tree <- update_num_tree
  out$update_num_tree <- FALSE

  return(out)

}

GetSigma <- function(X,Y) {

  stopifnot(is.matrix(X) | is.data.frame(X))

  if(is.data.frame(X)) {
    X <- model.matrix(~.-1, data = X)
  }


  fit <- cv.glmnet(x = X, y = Y)
  fitted <- predict(fit, X)
  sigma_hat <- sqrt(mean((fitted - Y)^2))

  return(sigma_hat)
}
```

---
**[Tool Result]**
# Complete File Contents

```cpp
#include "recbart.h"

using namespace arma;
using namespace Rcpp;

double probability_node_birth(Node* tree) {
  return tree->is_leaf ? 1.0 : 0.5;
}

Node* birth_node(Node* tree, double* leaf_node_probability) {
  std::vector<Node*> leafs = leaves(tree);
  Node* leaf = rand(leafs);
  *leaf_node_probability = 1.0 / ((double)leafs.size());

  return leaf;
}

Node* death_node(Node* tree, double* p_not_grand) {
  std::vector<Node*> ngb = not_grand_branches(tree);
  Node* branch = rand(ngb);
  *p_not_grand = 1.0 / ((double)ngb.size());

  return branch;
}

void birth_death(Node* tree, const MyData& data) {

  double p_birth = probability_node_birth(tree);

  if(unif_rand() < p_birth) {
    // Rcout << "doing birth\n";
    node_birth(tree, data);
  }
  else {
    // Rcout << "doing death\n";
    node_death(tree, data);
  }
}

void node_birth(Node* tree, const MyData& data) {

  // Rcout << "Sample leaf";
  double leaf_probability = 0.0;
  Node* leaf = birth_node(tree, &leaf_probability);

  // Rcout << "Compute prior";
  // int leaf_depth = leaf->depth;
  int leaf_depth = depth(leaf);
  double leaf_prior = growth_prior(leaf);

  // Get likelihood of current state
  // Rcout << "Current likelihood";
  double ll_before = tree->LogLT(data);
  ll_before += log(1.0 - leaf_prior);

  // Get transition probability
  // Rcout << "Transistion";
  double p_forward = log(probability_node_birth(tree) * leaf_probability);

  // Birth new leaves
  // Rcout << "Birth";
  leaf->BirthLeaves();

  // Get likelihood after
  // Rcout << "New Likelihood";
  double ll_after = tree->LogLT(data);
  ll_after += log(leaf_prior) +
    log(1.0 - growth_prior(leaf->left)) +
    log(1.0 - growth_prior(leaf->right));

  // Get Probability of reverse transition
  // Rcout << "Reverse";
  std::vector<Node*> ngb = not_grand_branches(tree);
  double p_not_grand = 1.0 / ((double)(ngb.size()));
  double p_backward = log((1.0 - probability_node_birth(tree)) * p_not_grand);

  // Do MH
  double log_trans_prob = ll_after + p_backward - ll_before - p_forward;
  if(log(unif_rand()) > log_trans_prob) {
    leaf->DeleteLeaves();
    leaf->var = 0;
    tree->LogLT(data);
  }
  else {
    // Rcout << "Accept!";
  }
}

void node_death(Node* tree, const MyData& data) {

  // Select branch to kill Children
  double p_not_grand = 0.0;
  Node* branch = death_node(tree, &p_not_grand);

  // Compute before likelihood
  // int leaf_depth = branch->left->depth;
  int leaf_depth = depth(branch->left);
  double leaf_prob = growth_prior(branch);
  double left_prior = growth_prior(branch->left);
  double right_prior = growth_prior(branch->right);
  double ll_before = tree->LogLT(data) +
    log(1.0 - left_prior) + log(1.0 - right_prior) + log(leaf_prob);

  // Compute forward transition prob
  double p_forward = log(p_not_grand * (1.0 - probability_node_birth(tree)));

  // Save old leafs, do not delete (they are dangling, need to be handled by the end)
  Node* left = branch->left;
  Node* right = branch->right;
  branch->left = branch;
  branch->right = branch;
  branch->is_leaf = true;

  // Compute likelihood after
  double ll_after = tree->LogLT(data) + log(1.0 - leaf_prob);

  // Compute backwards transition
  std::vector<Node*> leafs = leaves(tree);
  double p_backwards = log(1.0 / ((double)(leafs.size())) * probability_node_birth(tree));

  // Do MH and fix dangles
  double log_trans_prob = ll_after + p_backwards - ll_before - p_forward;
  if(log(unif_rand()) > log_trans_prob) {
    branch->left = left;
    branch->right = right;
    branch->is_leaf = false;
    tree->LogLT(data);
  }
  else {
    delete left;
    delete right;
  }
}

void change_decision_rule(Node* tree,
                          const MyData& data) {

  std::vector<Node*> ngb = not_grand_branches(tree);
  Node* branch = rand(ngb);

  // Calculate likelihood before proposal
  double ll_before = tree->LogLT(data);

  // save old split
  int old_feature = branch->var;
  double old_value = branch->val;
  double old_lower = branch->lower;
  double old_upper = branch->upper;

  // Modify the branch
  // branch->var = sample_class(hypers.s);
  branch->var = tree->hypers->SampleVar();
  branch->GetLimits();
  branch->val = (branch->upper - branch->lower) * unif_rand() + branch->lower;

  // Calculate likelihood after proposal
  double ll_after = tree->LogLT(data);

  // Do MH
  double log_trans_prob = ll_after - ll_before;

  if(log(unif_rand()) > log_trans_prob) {
    branch->var = old_feature;
    branch->val = old_value;
    branch->lower = old_lower;
    branch->upper = old_upper;
    tree->LogLT(data);
  }
}

/*Note: Because the shape of the Dirichlet will mostly be small, we sample from
  the Dirichlet distribution by sampling log-gamma random variables using the
  technique of Liu, Martin, and Syring (2017+) and normalizing using the
  log-sum-exp trick */
void UpdateS(std::vector<Node*>& forest) {

  Hypers* hypers = forest[1]->hypers;

  // Get shape vector
  vec shape_up = hypers->alpha / ((double)hypers->s.size()) * ones<vec>(hypers->s.size());
  shape_up = shape_up + get_var_counts(forest, *hypers);

  // Sample unnormalized s on the log scale
  for(int i = 0; i < shape_up.size(); i++) {
    hypers->logs(i) = rlgam(shape_up(i));
  }
  // Normalize s on the log scale, then exponentiate
  hypers->logs = hypers->logs - log_sum_exp(hypers->logs);
  hypers->s = exp(hypers->logs);

}

void do_burn_in(std::vector<Node*> forest,
                MyData& data,
                const Opts& opts) {

  for(int i = 0; i < opts.num_burn; i++) {
    if(i < opts.num_burn / 2) {
      IterateGibbsNoS(forest, data, opts);
    }
    else {
      IterateGibbsWithS(forest, data, opts);
    }

    if((i+1) % opts.num_print == 0) {
      Rcpp::Rcout << "Finishing warmup " << i + 1 << "\n";
    }
  }
}
```

Now let me get the header file for the full struct definitions, and then look at the GammaForest equivalent.

---
**[Tool Result]**
# RECBART Header File Analysis

Here is the complete file content with all struct definitions and method declarations:

```cpp
#ifndef RECBART_H
#define RECBART_H

#include <RcppArmadillo.h>
#include "functions.h"
#include "slice.h"

// THINGS TO CHANGE WHEN ADDING NEW FEATURES:
// - The parameters in Hypers should be changed to reflect the current situation
// - By design, none of the changes to tree topology will need to be changed
// - MyData should be changed to reflect changes to the format of the data
//   - My Data includes also the estimated forest predictions (or, leave-one-out predictions)
//     to be used in the algorithm. It might contain additional information; the important
//     point is that it includes the relevant leave-one-out information to be used when
//     computed LogLT
// - In general, LogLT will need to be changed to reflect what is going on in the model
// - Other than these changes, you will also need to write new updates for the parameters.
//   - These type of updates are Node::UpdateMu()
//   - Depending on how predictions are being done, predict may need to be changed
// - Depending on the nature of the backfitting, you will also need to change
//   TreeBackfit, IterateGibbsNoS, and IterateGibbsWithS
// - The change to TreeBackfit is done by changing the functions Backfit and Refit
// - Need to change SuffStats, which is also model specific

struct Hypers;
struct Node;
struct MyData;
struct Cluster;

struct Hypers {

  // Tree parameters
  double alpha;
  double gamma;
  double beta;
  int num_trees;

  // Regression variance parameters
  double a_tau;
  double b_tau;
  double tau_0;
  double scale_sigma;

  // Regression mean parameters
  double kappa;

  // Classification parameters
  double theta_0;
  double sigma_theta;

  // Alpha hyperparameters
  double alpha_scale;
  double alpha_shape_1;
  double alpha_shape_2;

  // Variance hyperparameters
  double sigma_theta_hat;
  double sigma_mu_hat;

  // splitting prob parameters
  arma::vec s;
  arma::vec logs;

  // Grouping
  int num_groups;
  arma::uvec group;
  std::vector<std::vector<unsigned int> > group_to_vars;

  // Constructor
  Hypers(const arma::mat& X, const arma::uvec& group, Rcpp::List hypers);

  // Functions
  void UpdateAlpha();
  void UpdateTau(MyData& mydata);
  int SampleVar() const;

};

struct MyData {
  arma::mat X;
  arma::mat W;
  arma::vec Y;
  arma::vec Z;
  arma::uvec delta;
  arma::vec mu_hat;
  arma::vec tau_hat;
  arma::vec theta_hat;

  MyData(arma::mat& Xx, arma::mat& Ww, arma::vec& Yy,
         arma::uvec& deltax, double tau_0, double theta_0)
  : X(Xx), W(Ww), Y(Yy), delta(deltax) {

    mu_hat = arma::zeros<arma::vec>(Xx.n_rows);
    tau_hat = tau_0 * arma::ones<arma::vec>(Xx.n_rows);
    theta_hat = theta_0 + arma::zeros<arma::vec>(Ww.n_rows);
    Z = arma::zeros<arma::vec>(delta.n_elem);

    for(int i = 0; i < delta.n_elem; i++) {
      if(delta(i) == 0) {
        Z(i) = randnt(theta_hat(i), 1.0, R_NegInf, 0.0);
      } else {
        Z(i) = randnt(theta_hat(i), 1.0, 0.0, R_PosInf);
      }
    }
  }
};

struct SuffStats {
  double sum_v_Y;
  double sum_v_Y_sq;
  double sum_v;
  double sum_log_v;
  double n;
  double sum_Z;
  double sum_Z_sq;
  double n_Z;

SuffStats() : sum_v_Y(0.0), sum_v_Y_sq(0.0), sum_v(0.0), sum_log_v(0.0), n(0.0){;}

};

struct Node {
  bool is_leaf;
  bool is_root;
  Node* left;
  Node* right;
  Node* parent;

  // Branch parameters
  int var;
  double val;
  double lower;
  double upper;
  int depth;

  // Leaf parameters
  double mu;
  double tau;
  double theta;

  SuffStats ss;

  // Hyperparameters
  Hypers* hypers;

  void Root();
  void GetLimits();
  void BirthLeaves();
  bool is_left();
  void DeleteLeaves();
  void UpdateParams(MyData& data);
  double LogLT(const MyData& data);
  void UpdateSuffStat(const MyData& data);
  void ResetSuffStat();
  void AddSuffStat(const MyData& data, int i);
  void AddSuffStatZ(const MyData& data, int i);

  Node(Hypers* hypers_);
  Node(Node* parent);
  ~Node();
};

struct Opts {
  int num_burn;
  int num_thin;
  int num_save;
  int num_print;

  bool update_s;
  bool update_alpha;

  Opts() : update_s(true), update_alpha(true) {

    num_burn = 1;
    num_thin = 1;
    num_save = 1;
    num_print = 100;

  }

  Opts(int nburn, int nthin, int nsave,
       int nprint, bool updates, bool updatealpha) :
  num_burn(nburn), num_thin(nthin), num_save(nsave), num_print(nprint),
  update_s(updates), update_alpha(updatealpha) {;}

  Opts(Rcpp::List opts) {
    num_burn = opts["num_burn"];
    num_thin = opts["num_thin"];
    num_save = opts["num_save"];
    num_print = opts["num_print"];
    update_s = opts["update_s"];
    update_alpha = opts["update_alpha"];
  }
};

struct Cluster {
  arma::vec V_mu;
  arma::vec V_theta;
  arma::vec V_tau;

  std::vector<arma::uvec> cluster_to_idx;
  arma::uvec cluster;
  std::vector<arma::uvec> clusterw_to_idx;
  arma::uvec clusterw;


  double sigma_V_mu;
  double sigma_V_theta;
  double a_V_tau;

  Cluster(const arma::uvec& cluster, const arma::uvec& clusterw);

};

// Node functions
double growth_prior(Node* node);
int depth(Node* node);
void leaves(Node* x, std::vector<Node*>& leafs);
std::vector<Node*> leaves(Node* x);
std::vector<Node*> not_grand_branches(Node* tree);
void not_grand_branches(std::vector<Node*>& ngb, Node* node);
Node* rand(std::vector<Node*> ngb);
arma::uvec get_var_counts(std::vector<Node*>& forest, const Hypers& hypers);
void get_var_counts(arma::uvec& counts, Node* node, const Hypers& hypers);
double forest_loglik(std::vector<Node*>& forest);
double tree_loglik(Node* node);
std::vector<Node*> init_forest(Hypers& hypers);

// Tree MCMC
double probability_node_birth(Node* tree);
Node* birth_node(Node* tree, double* leaf_node_probability);
Node* death_node(Node* tree, double* p_not_grand);
void birth_death(Node* tree, const MyData& data);
void node_birth(Node* tree, const MyData& data);
void node_death(Node* tree, const MyData& data);
void change_decision_rule(Node* tree, const MyData& data);

// Other MCMC
void UpdateS(std::vector<Node*>& forest);
void UpdateZ(MyData& data);
void UpdateSigmaParam(std::vector<Node*>& forest);
arma::mat get_params(std::vector<Node*>& forest);
void get_params(Node* n, std::vector<double>& mu,
                std::vector<double>& tau, std::vector<double>& theta);

void IterateGibbsNoS(std::vector<Node*>& forest,
                     MyData& data,
                     const Opts& opts);
void IterateGibbsWithS(std::vector<Node*>& forest,
                       MyData& data,
                       const Opts& opts);
void do_burn_in(std::vector<Node*> forest, MyData& data, const Opts& opts);
void TreeBackfit(std::vector<Node*>& forest,
                 MyData& mydata,
                 const Opts& opts);
void BackFit(Node* tree, MyData& data);
void Refit(Node* tree, MyData& data);

// Predictions
arma::mat predict_reg(Node* tree, MyData& data);
arma::mat predict_reg(Node* tree, arma::mat& X);
arma::rowvec predict_reg(Node* n, arma::rowvec& x);
arma::mat predict_reg(std::vector<Node*> forest, arma::mat& X);
arma::vec predict_theta(Node* tree, MyData& data);
arma::vec predict_theta(Node* tree, arma::mat& W);
double predict_theta(Node* tree, arma::rowvec& x);
arma::vec predict_theta(std::vector<Node*> forest, arma::mat& W);

// Random effects
void UpdateVtheta(Cluster& cluster, MyData& data);
void UpdateVmu(Cluster& cluster, MyData& data);
void UpdateVars(Cluster& cluster, MyData& data);
void UpdateVtau(Cluster& cluster, MyData& data);
void UpdateShape(Cluster& cluster);

#endif
```

This header implements a Bayesian additive regression trees model with support for survival analysis, classification, and random effects.

---
**[Tool Result]**
# Complete File Contents

Here is the entire header file verbatim:

```cpp
#ifndef RECBART_H
#define RECBART_H

#include <RcppArmadillo.h>
#include "functions.h"
#include "slice.h"

// THINGS TO CHANGE WHEN ADDING NEW FEATURES:
// - The parameters in Hypers should be changed to reflect the current situation
// - By design, none of the changes to tree topology will need to be changed
// - MyData should be changed to reflect changes to the format of the data
//   - My Data includes also the estimated forest predictions (or, leave-one-out predictions)
//     to be used in the algorithm. It might contain additional information; the important
//     point is that it includes the relevant leave-one-out information to be used when
//     computed LogLT
// - In general, LogLT will need to be changed to reflect what is going on in the model
// - Other than these changes, you will also need to write new updates for the parameters.
//   - These type of updates are Node::UpdateMu()
//   - Depending on how predictions are being done, predict may need to be changed
// - Depending on the nature of the backfitting, you will also need to change
//   TreeBackfit, IterateGibbsNoS, and IterateGibbsWithS
// - The change to TreeBackfit is done by changing the functions Backfit and Refit
// - Need to change SuffStats, which is also model specific

struct Hypers;
struct Node;
struct MyData;

struct Hypers {

  // Tree parameters
  double alpha;
  double gamma;
  double beta;
  int num_trees;

  // Gamma parameters
  double a_lambda;
  double b_lambda;
  double shape;
  double lambda_0;

  // Classification parameters
  double theta_0;
  double sigma_theta;

  // Alpha hyperparameters
  double alpha_scale;
  double alpha_shape_1;
  double alpha_shape_2;

  // Variance hyperparameters
  /* double sigma_theta_hat; */
  /* double sigma_mu_hat; */

  // splitting prob parameters
  arma::vec s;
  arma::vec logs;

  // Grouping
  int num_groups;
  arma::uvec group;
  std::vector<std::vector<unsigned int> > group_to_vars;

  // Constructor
  Hypers(const arma::mat& X, const arma::uvec& group, Rcpp::List hypers);

  // Functions
  void UpdateAlpha();
  /* void UpdateTau(MyData& mydata); */
  int SampleVar() const;

};

struct MyData {
  arma::mat X;
  arma::mat W;
  arma::vec Y;
  arma::vec Z;
  arma::uvec delta;
  arma::vec lambda_hat;
  arma::vec theta_hat;

  MyData(arma::mat& Xx, arma::mat& Ww, arma::vec& Yy,
         arma::uvec& deltax, double lambda_0, double theta_0)
  : X(Xx), W(Ww), Y(Yy), delta(deltax) {

    lambda_hat = lambda_0 * arma::ones<arma::vec>(Xx.n_rows);
    theta_hat = theta_0 + arma::zeros<arma::vec>(Ww.n_rows);
    Z = arma::zeros<arma::vec>(delta.n_elem);

    for(int i = 0; i < delta.n_elem; i++) {
      if(delta(i) == 0) {
        Z(i) = randnt(theta_hat(i), 1.0, R_NegInf, 0.0);
      } else {
        Z(i) = randnt(theta_hat(i), 1.0, 0.0, R_PosInf);
      }
    }
  }
};

struct SuffStats {
  double sum_v_Y;
  double sum_log_Y;
  double sum_log_v;
  double n;
  double sum_Z;
  double sum_Z_sq;
  double n_Z;

SuffStats() : sum_v_Y(0.0), sum_log_Y(0.0), sum_log_v(0.0), n(0.0), sum_Z(0.0), sum_Z_sq(0.0), n_Z(0.0){;}

};

struct Node {
  bool is_leaf;
  bool is_root;
  Node* left;
  Node* right;
  Node* parent;

  // Branch parameters
  int var;
  double val;
  double lower;
  double upper;
  int depth;

  // Leaf parameters
  double lambda;
  double theta;

  SuffStats ss;

  // Hyperparameters
  Hypers* hypers;

  void Root();
  void GetLimits();
  void BirthLeaves();
  bool is_left();
  void DeleteLeaves();
  void UpdateParams(MyData& data);
  double LogLT(const MyData& data);
  void UpdateSuffStat(const MyData& data);
  void ResetSuffStat();
  void AddSuffStat(const MyData& data, int i);
  void AddSuffStatZ(const MyData& data, int i);

  Node(Hypers* hypers_);
  Node(Node* parent);
  ~Node();
};

struct Opts {
  int num_burn;
  int num_thin;
  int num_save;
  int num_print;

  bool update_s;
  bool update_alpha;

  Opts() : update_s(true), update_alpha(true) {

    num_burn = 1;
    num_thin = 1;
    num_save = 1;
    num_print = 100;

  }

  Opts(int nburn, int nthin, int nsave,
       int nprint, bool updates, bool updatealpha) :
  num_burn(nburn), num_thin(nthin), num_save(nsave), num_print(nprint),
  update_s(updates), update_alpha(updatealpha) {;}

  Opts(Rcpp::List opts) {
    num_burn = opts["num_burn"];
    num_thin = opts["num_thin"];
    num_save = opts["num_save"];
    num_print = opts["num_print"];
    update_s = opts["update_s"];
    update_alpha = opts["update_alpha"];
  }
};

// Node functions
double growth_prior(Node* node);
int depth(Node* node);
void leaves(Node* x, std::vector<Node*>& leafs);
std::vector<Node*> leaves(Node* x);
std::vector<Node*> not_grand_branches(Node* tree);
void not_grand_branches(std::vector<Node*>& ngb, Node* node);
Node* rand(std::vector<Node*> ngb);
arma::uvec get_var_counts(std::vector<Node*>& forest, const Hypers& hypers);
void get_var_counts(arma::uvec& counts, Node* node, const Hypers& hypers);
double forest_loglik(std::vector<Node*>& forest);
double tree_loglik(Node* node);
std::vector<Node*> init_forest(Hypers& hypers);

// Tree MCMC
double probability_node_birth(Node* tree);
Node* birth_node(Node* tree, double* leaf_node_probability);
Node* death_node(Node* tree, double* p_not_grand);
void birth_death(Node* tree, const MyData& data);
void node_birth(Node* tree, const MyData& data);
void node_death(Node* tree, const MyData& data);
void change_decision_rule(Node* tree, const MyData& data);

// Other MCMC
void UpdateS(std::vector<Node*>& forest);
void UpdateZ(MyData& data);
/* void UpdateSigmaParam(std::vector<Node*>& forest); */
/* arma::mat get_params(std::vector<Node*>& forest); */
/* void get_params(Node* n, std::vector<double>& mu, */
/*                 std::vector<double>& tau, std::vector<double>& theta); */
void UpdateShape(Hypers* hypers, MyData& data);


/* arma::vec loglik_data(const arma::vec& Y, const arma::vec& rho, const Hypers& hypers); */
void IterateGibbsNoS(std::vector<Node*>& forest,
                     MyData& data,
                     const Opts& opts);
void IterateGibbsWithS(std::vector<Node*>& forest,
                       MyData& data,
                       const Opts& opts);
void do_burn_in(std::vector<Node*> forest, MyData& data, const Opts& opts);
void TreeBackfit(std::vector<Node*>& forest,
                 MyData& mydata,
                 const Opts& opts);
void BackFit(Node* tree, MyData& data);
void Refit(Node* tree, MyData& data);

// Predictions
arma::vec predict_reg(Node* tree, MyData& data);
arma::vec predict_reg(Node* tree, arma::mat& X);
double predict_reg(Node* n, arma::rowvec& x);
arma::vec predict_reg(std::vector<Node*> forest, arma::mat& X);
arma::vec predict_theta(Node* tree, MyData& data);
arma::vec predict_theta(Node* tree, arma::mat& W);
double predict_theta(Node* tree, arma::rowvec& x);
arma::vec predict_theta(std::vector<Node*> forest, arma::mat& W);

#endif
```

This file is the complete header, containing all structs and function declarations for the RECBART (Regression with Classification and Binomial ARtificial Tree) implementation.

Now let me get the GammaForest's modelspecific.cpp to see how the Gamma likelihood differs.

---
**[Tool Result]**
# Complete File Contents

```cpp
#include "recbart.h"

using namespace arma;
using namespace Rcpp;

// arma::vec loglik_data(const arma::vec& Y,
//                       const arma::vec& rho,
//                       const Hypers& hypers) {

//   vec out = zeros<vec>(Y.size());
//   for(int i = 0; i < Y.size(); i++) {
//     out(i) = Y(i) * rho(i) - std::exp(rho(i)) - R::lgammafn(Y(i) + 1);
//   }
//   return out;
// }


void IterateGibbsNoS(std::vector<Node*>& forest,
                     MyData& data,
                     const Opts& opts) {

  TreeBackfit(forest, data, opts);
  UpdateShape(forest[0]->hypers, data);
  Rcpp::checkUserInterrupt();
}

void IterateGibbsWithS(std::vector<Node*>& forest,
                       MyData& data,
                       const Opts& opts) {

  IterateGibbsNoS(forest, data, opts);
  if(opts.update_s) UpdateS(forest);
  if(opts.update_alpha) forest[0]->hypers->UpdateAlpha();

}

void TreeBackfit(std::vector<Node*>& forest,
                 MyData& data,
                 const Opts& opts) {

  double MH_BD = 0.7;
  Hypers* hypers = forest[0]->hypers;
  for(int t = 0; t < hypers->num_trees; t++) {
    BackFit(forest[t], data);
    if(forest[t]->is_leaf || unif_rand() < MH_BD) {
      birth_death(forest[t], data);
    }
    else {
      change_decision_rule(forest[t], data);
    }
    forest[t]->UpdateParams(data);
    Refit(forest[t], data);
  }
}

arma::vec predict_reg(Node* tree, MyData& data) {
  int N = data.X.n_rows;
  mat out = zeros<vec>(N);
  for(int i = 0; i < N; i++) {
    rowvec x = data.X.row(i);
    out.row(i) = predict_reg(tree,x);
  }
  return out;
}

arma::vec predict_reg(Node* tree, arma::mat& X) {
  int N = X.n_rows;
  vec out = zeros<vec>(N);
  for(int i = 0; i < N; i++) {
    rowvec x = X.row(i);
    out.row(i) = predict_reg(tree,x);
  }
  return out;
}

double predict_reg(Node* n, rowvec& x) {
  if(n->is_leaf) {
    return n->lambda;
  }
  if(x(n->var) <= n->val) {
    return predict_reg(n->left, x);
  }
  else {
    return predict_reg(n->right, x);
  }
}

arma::vec predict_theta(std::vector<Node*> forest, arma::mat& W) {
  int N = forest.size();
  vec out = zeros<vec>(W.n_rows);
  for(int n = 0 ; n < N; n++) {
    out = out + predict_theta(forest[n], W);
  }
  return out;
}

arma::vec predict_reg(std::vector<Node*> forest, arma::mat& X) {
  int N = forest.size();
  mat out = zeros<vec>(X.n_rows);
  for(int n = 0 ; n < N; n++) {
    out = out + predict_reg(forest[n], X);
  }
  return out;
}

arma::vec predict_theta(Node* tree, arma::mat& W) {
  int N = W.n_rows;
  vec out = zeros<vec>(N);
  for(int i = 0; i < N; i++) {
    rowvec w = W.row(i);
    out(i) = predict_theta(tree,w);
  }
  return out;
}

arma::vec predict_theta(Node* tree, MyData& data) {
  int N = data.W.n_rows;
  vec out = zeros<vec>(N);
  for(int i = 0; i < N; i++) {
    rowvec w = data.W.row(i);
    out(i) = predict_theta(tree,w);
  }
  return out;
}

double predict_theta(Node* n, rowvec& w) {
  if(n->is_leaf) {
    return n->theta;
  }
  if(w(n->var) <= n->val) {
    return predict_theta(n->left, w);
  }
  else {
    return predict_theta(n->right,w);
  }
}

void BackFit(Node* tree, MyData& data) {
  vec lambda = predict_reg(tree, data);
  vec theta = predict_theta(tree, data);
  data.lambda_hat = data.lambda_hat / lambda;
  data.theta_hat = data.theta_hat - theta;
}

void Refit(Node* tree, MyData& data) {
  vec lambda = predict_reg(tree, data);
  vec theta = predict_theta(tree, data);
  data.lambda_hat = data.lambda_hat % lambda;
  data.theta_hat = data.theta_hat + theta;
}

void Node::UpdateParams(MyData& data) {

  UpdateSuffStat(data);
  std::vector<Node*> leafs = leaves(this);
  int num_leaves = leafs.size();
  double a = pow(hypers->sigma_theta, -2.0);
  for(int i = 0; i < num_leaves; i++) {
    Node* l      = leafs[i];

    double a_up = hypers->a_lambda + l->ss.n * hypers->shape;
    double b_up = hypers->b_lambda + hypers->shape * l->ss.sum_v_Y;

    l->lambda = R::rgamma(a_up, 1.0 / b_up);

    double theta_hat = l->ss.sum_Z / (l->ss.n_Z + a);
    double sigma_theta = pow(l->ss.n_Z + a, -0.5);
    l->theta = theta_hat + norm_rand() * sigma_theta;

  }
}

double Node::LogLT(const MyData& data) {

  UpdateSuffStat(data);
  std::vector<Node*> leafs = leaves(this);


  double out = 0.0;
  int num_leaves = leafs.size();
  double a = pow(hypers->sigma_theta, -2.0);
  double shape = hypers->shape;
  double log_shape = log(hypers->shape);
  double lgamshape = R::lgammafn(shape);
  double a_lambda = hypers->a_lambda;
  double lgama = R::lgammafn(a_lambda);
  double b_lambda = hypers->b_lambda;
  double logb = log(b_lambda);

  for(int i = 0; i < num_leaves; i++) {

    // Define stuff
    Node* l = leafs[i];
    double n = l->ss.n;
    double n_Z = l->ss.n_Z;
    double R_bar = l->ss.sum_Z / n_Z;
    double SSE_Z = l->ss.sum_Z_sq - n_Z * R_bar * R_bar;


    if(n > 0.0) {
      out +=
        n * shape * log_shape
        + l->ss.sum_log_v * shape
        - n * lgamshape
        + (shape - 1.0) * l->ss.sum_log_Y 
        + a_lambda * logb
        - lgama
        + R::lgammafn(a_lambda + n * shape)
        - (a_lambda + n * shape) * log(b_lambda + shape * l->ss.sum_v_Y);
    }

    // Likelihood for classification
    if(n_Z > 0.0) {
      out += 0.5 * log(a / (n_Z + a)) - n_Z * M_LN_SQRT_2PI
        - 0.5 * (SSE_Z + n_Z * a * R_bar * R_bar / (n_Z + a));
    }

  }
  return out;
}

void Node::UpdateSuffStat(const MyData& data) {
  ResetSuffStat();
  int N = data.X.n_rows;
  for(int i = 0; i < N; i++) {
    AddSuffStat(data, i);
  }
  int M = data.W.n_rows;
  for(int i = 0; i < M; i++) {
    AddSuffStatZ(data,i);
  }
}

void Node::AddSuffStat(const MyData& data, int i) {
  ss.sum_log_v += log(data.lambda_hat(i));
  ss.sum_v_Y += data.lambda_hat(i) * data.Y(i);
  ss.sum_log_Y += std::log(data.Y(i));
  ss.n += 1.0;

  if(!is_leaf) {
    double x = data.X(i,var);
    if(x <= val) {
      left->AddSuffStat(data,i);
    } else {
      right->AddSuffStat(data,i);
    }
  }
}

void Node::AddSuffStatZ(const MyData& data, int i) {
  double Z = data.Z(i) - data.theta_hat(i);
  ss.sum_Z += Z;
  ss.sum_Z_sq += Z * Z;
  ss.n_Z += 1.0;

  if(!is_leaf) {
    double w = data.W(i,var);
    if(w <= val) {
      left->AddSuffStatZ(data,i);
    } else {
      right->AddSuffStatZ(data,i);
    }
  }
}

void Node::ResetSuffStat() {
  ss.sum_v_Y    = 0.0;
  ss.sum_log_Y  = 0.0;
  ss.sum_log_v  = 0.0;
  ss.n          = 0.0;
  ss.sum_Z      = 0.0;
  ss.sum_Z_sq   = 0.0;
  ss.n_Z        = 0.0;
  if(!is_leaf) {
    left->ResetSuffStat();
    right->ResetSuffStat();
  }
}

double cauchy_jacobian(double tau, double sigma_hat) {
  double sigma = pow(tau, -0.5);
  int give_log = 1;

  double out = Rf_dcauchy(sigma, 0.0, sigma_hat, give_log);
  out = out - M_LN2 - 3.0 / 2.0 * log(tau);

  return out;

}


// // void UpdateZ(MyData& data) {

// //   int N = data.Z.n_elem;

// //   for(int i = 0; i < N; i++) {

// //     if(data.delta(i) == 0) {
// //       data.Z(i) = randnt(data.theta_hat(i), 1.0, R_NegInf, 0.0);
// //     }
// //     else {
// //       data.Z(i) = randnt(data.theta_hat(i), 1.0, 0.0, R_PosInf);
// //     }
// //   }
// // }

void UpdateShape(Hypers* hypers, MyData& data) {

  double sum_log_v = sum(log(data.lambda_hat));
  double sum_log_Y = sum(log(data.Y));
  double n = data.Y.size();
  double sum_v_Y = sum(data.Y % data.lambda_hat);
  ShapeWeight* shape_weight = new ShapeWeight(sum_log_v, sum_log_Y, sum_v_Y, n);

  double sigma_old = pow(hypers->shape, -0.5);
  double sigma_new = slice_sampler(sigma_old, shape_weight, 1.0, 0.0, R_PosInf);
  hypers->shape = pow(sigma_new, -2.0);
  delete shape_weight;
}

void UpdateZ(MyData& data) {

  int N = data.Z.n_elem;

  for(int i = 0; i < N; i++) {

    double u = unif_rand();
    double Z = 0.0;
    if(data.delta(i) == 0) {
      data.Z(i) = -R::qnorm((1.0 - u) * R::pnorm(data.theta_hat(i), 0.0, 1.0, 1, 0) + u, 0.0, 1.0,1,0);
    }
    else {
      data.Z(i) = R::qnorm((1.0 - u) * R::pnorm(-data.thet

Now let me check the README for the paper's high-level explanation.

---
**[Tool Result]**
# SharedForest and GammaForest: Shared Tree Topology BART Models

## Overview

This repository provides two R packages (`SharedForest` and `GammaForest`) implementing Bayesian Additive Regression Trees (BART) models that share tree topologies across multiple responses, as described in research by Linero, Sinha, and Lipsitz.

## Installation

Both packages require installation via command line:

```
R CMD INSTALL ./GammaForest/
R CMD INSTALL ./SharedForest/
```

The developers confirm testing on Mac OSX and Linux systems. Predictors must be scaled to the [0,1] interval using quantile normalization from the SoftBart package.

## SharedForest: Heteroskedastic Models

The `SharedForest` package models:
- Mean response: Y_i ~ Normal(f(X_i), σ²(X_i))
- Binary outcome: δ_k ~ Bernoulli(h(W_k))

This framework accommodates zero-inflated log-normal distributions by log-transforming non-zero responses and using δ_k as a non-zero indicator.

**Basic workflow:**
1. Scale response Y to mean 0, standard deviation 1
2. Create hyperparameters: `hypers <- Hypers(X = X, Y = Y_scale, W = W, delta = delta)`
3. Configure options: `opts <- Opts(num_burn = 2000, num_thin = 1, num_save = 2000, num_print = 10)`
4. Fit model using `SharedBart()` function

## GammaForest: Gamma/Probit Models

The `GammaForest` package implements:
- Gamma response: Y_i ~ Gam(α, α·f(X_i))
- Binary outcome: δ_k ~ Bernoulli(h(W_k))

Zero-inflated gamma models require δ_k to indicate non-zero values (no log transformation needed). The interface mirrors `SharedForest` but uses `GammaBart()` for fitting.

## Output

**SharedForest returns:**
- `mu_hat`: samples of f(X_i)
- `tau_hat`: samples of σ⁻²(X_i)
- `theta_hat`: samples of h(W_k)
- Test set predictions for each quantity

**GammaForest returns:**
- `lambda_hat`: samples of f(X_i)
- `theta_hat`: samples of h(W_k)
- `shape`: shape parameter α
- Variable importance estimates

## Development Status

The code is actively developed with incomplete documentation. Users should stick to default hyperparameter settings unless thoroughly familiar with the methodology.

I now have a comprehensive picture of the SharedForest implementation. Let me also check whether the README or paper describes the model equations more formally, and look at how `predict_reg` combines trees -- particularly the multiplicative tau composition.

Let me read the existing research doc to make sure my findings align with and extend what's already there.

---
**[Tool Result]**
     1→# Joint Hurdle BCF: Research Notes
     2→
     3→Research findings from the BCF spike (feat/bcf-spike, March 2026) on extending
     4→BCF to handle zero-inflated revenue outcomes via shared hurdle tree structure.
     5→
     6→## Problem Statement
     7→
     8→E-commerce revenue per visitor (RPV) has a zero-inflated semicontinuous
     9→distribution: most visitors don't convert (revenue=0), converters have
    10→right-skewed positive revenue. Standard BCF assumes Gaussian or probit
    11→likelihoods — neither handles this structure.
    12→
    13→The spike's independent decomposition (binary BCF for conversion + continuous
    14→BCF for log-severity, composed post hoc) works but loses power:
    15→- Severity model only sees converters (~25-35% of data)
    16→- Errors compound during RPV composition (p1*m1 - p0*m0)
    17→- No shared tree structure between components
    18→
    19→Empirical result (test_rpv_group_recovery.py, n=2000, sigma=1.0):
    20→- Per-visitor RPV RMSE: 6.31
    21→- Group-level RPV RMSE: 4.27 (1.5x improvement from averaging)
    22→- Sign accuracy: 4/4, rank correlation: 0.80
    23→
    24→## Proposed Approach: Shared Hurdle Leaf BCF
    25→
    26→Each leaf node simultaneously estimates both conversion probability and
    27→severity parameters. Splits evaluated against the joint hurdle likelihood.
    28→
    29→Architecture:
    30→```
    31→mu_forest: 200 hurdle-leaf trees (prognostic conversion + severity, shared splits)
    32→tau_forest: 50 hurdle-leaf trees (treatment conversion + severity, shared splits)
    33→```
    34→
    35→Within each forest, tree structure is shared across hurdle components. Between
    36→forests (mu vs tau), tree structure is independent — this is standard BCF
    37→design because prognostic structure and treatment effect structure are
    38→typically different functions of covariates.
    39→
    40→## Key Prior Art
    41→
    42→### Linero, Sinha & Lipsitz (2020) — THE critical reference
    43→
    44→**"Semiparametric Mixed-Scale Models Using Shared Bayesian Forests"**
    45→Biometrics 76(1), 131-144. arXiv: [1809.08521](https://arxiv.org/abs/1809.08521)
    46→
    47→Implements exactly the shared-tree hurdle mechanism: single BART ensemble where
    48→all trees shared across binary (probit) + continuous (Gamma/LogNormal)
    49→components. Each leaf produces parameters for both components. Splits evaluated
    50→against joint integrated likelihood.
    51→
    52→Applied to healthcare expenditure data (MEPS) — same zero-inflated
    53→semicontinuous structure as e-commerce revenue.
    54→
    55→Key finding: sharing trees "often very beneficial, particularly in sparse
    56→high-dimensional problems in which variable selection must be conducted."
    57→
    58→**Code:** [github.com/theodds/SharedForestPaper](https://github.com/theodds/SharedForestPaper)
    59→- `SharedForest` package: heteroscedastic normal/probit
    60→- `GammaForest` package: gamma/probit
    61→Both implement shared-tree hurdle models. This is the implementation reference
    62→for building the hurdle leaf model in StochTree.
    63→
    64→### Hahn, Murray & Carvalho (2020) — BCF
    65→
    66→**"Bayesian Regression Tree Models for Causal Inference"**
    67→Bayesian Analysis 15(3), 965-1056. arXiv: [1706.09523](https://arxiv.org/abs/1706.09523)
    68→
    69→The BCF paper. Introduces mu/tau decomposition with regularization-induced
    70→confounding (RIC) protection. See "BCF vs BART Primer" section below.
    71→
    72→### McJames, Parnell, Goh & O'Shea (2025) — Multivariate BCF
    73→
    74→**"Bayesian Causal Forests for Multivariate Outcomes"**
    75→JRSS-A 188(2), 428+. arXiv: [2303.04874](https://arxiv.org/abs/2303.04874)
    76→
    77→Extends BCF to multiple correlated continuous outcomes with shared tree
    78→structure across outcome dimensions. Demonstrates feasibility of shared-tree
    79→BCF across outcomes, but limited to MVN — no mixed outcome types.
    80→
    81→### Chiroque-Solano et al. (2025) — HOBZ-BART
    82→
    83→**"BART for zero-and-one inflated data for Predicting ITE in Alcohol Use Disorder"**
    84→arXiv: [2507.19848](https://arxiv.org/abs/2507.19848), July 2025
    85→
    86→Extends Linero's shared-forest to 3-component sequential hurdle (zero/Beta/one).
    87→Uses PITE (predicted individual treatment effects), NOT BCF causal structure.
    88→No mu/tau decomposition. More exotic than needed for our case.
    89→
    90→### Oganisian, Mitra & Roy (2021) — BNP causal + zero-inflated
    91→
    92→**"A BNP Model for Zero-Inflated Outcomes: Prediction, Clustering, and Causal Estimation"**
    93→Biometrics 77(1), 125-135. arXiv: [1810.09494](https://arxiv.org/abs/1810.09494)
    94→
    95→Dirichlet Process mixture approach (not tree-based). Same problem, different method.
    96→
    97→### Kim, Li, Xu & Liao (2024)
    98→
    99→**"BNP Model for HTE With Zero-Inflated Data"**
   100→Statistics in Medicine. DOI: 10.1002/sim.10266
   101→
   102→Enriched DP mixture for heterogeneous treatment effects on zero-inflated
   103→outcomes. Decomposes into overall CATE + effect on zero-probability.
   104→DP mixtures, not trees.
   105→
   106→### Gubela, Lessmann & Jaroszewicz (2020) — Revenue uplift
   107→
   108→**"Response Transformation and Profit Decomposition for Revenue Uplift Modeling"**
   109→EJOR 283(2), 647-661. arXiv: [1911.08729](https://arxiv.org/abs/1911.08729)
   110→
   111→Two-stage meta-learner approach to revenue uplift. Frequentist, not Bayesian.
   112→Addresses same business problem from marketing/operations research angle.
   113→
   114→### Hitsch, Misra & Zhang (2024) — HTE targeting framework
   115→
   116→**"Heterogeneous Treatment Effects and Optimal Targeting Policy Evaluation"**
   117→QME 22(2), 115-168.
   118→
   119→Canonical marketing-science framing for HTE-based targeting. Off-the-shelf
   120→methods on continuous outcomes. No hurdle decomposition.
   121→
   122→## Novelty Assessment
   123→
   124→| Component | Prior art? |
   125→|---|---|
   126→| Shared hurdle trees in BART | Linero et al. 2020 |
   127→| BCF mu/tau causal decomposition | Hahn et al. 2020 |
   128→| Multivariate BCF across outcomes | McJames et al. 2025 (MVN only) |
   129→| BNP causal + zero-inflated | Oganisian 2021, Kim 2024 (DP, not trees) |
   130→| **Shared hurdle + BCF causal** | **Unpublished** |
   131→
   132→The triple intersection (shared hurdle leaves + BCF mu/tau + e-commerce
   133→application) hasn't been published. But the statistical innovation is
   134→compositional — "Linero (2020) applied to BCF."
   135→
   136→## Publication Strategy
   137→
   138→**Strongest angle: applied paper in marketing journal.**
   139→- Marketing Science, QME, Journal of Marketing Research
   140→- Pitch: decomposition of RPV treatment effects into conversion vs severity
   141→  channels, heterogeneously by customer features
   142→- Nobody in marketing literature has done this
   143→- Needs: real e-commerce data, not just simulations
   144→
   145→**Viable: applied ML venue.**
   146→- KDD Applied Data Science, WWW
   147→- Pitch: end-to-end experimentation platform with hurdle BCF + synthetic
   148→  calibration framework
   149→- Needs: production deployment evidence
   150→
   151→**Weak: pure methods venue.**
   152→- Bayesian Analysis, JMLR — compositional contribution unlikely to clear bar
   153→
   154→## Implementation Path
   155→
   156→### Phase 1: Port to StochTree (no C++ changes)
   157→Replicate current independent decomposition using StochTree's prototype
   158→interface. Faster XBART sampler should improve ESS/mixing (fixing CI coverage
   159→problems from PyMC-BART's PGBART). Validate against spike results.
   160→
   161→### Phase 2: Joint hurdle leaf model (C++ work, ~250 lines)
   162→Build HurdleSuffStat + HurdleLeafModel in StochTree C++ core using Linero's
   163→SharedForest as the reference imple

I now have all the information needed. Let me write the comprehensive research findings.

---

## Research Findings: Linero et al. SharedForest Implementation

### 1. What EXACTLY Makes a "Shared Forest" Different from Two Independent Forests

The fundamental insight is architectural: **a single tree topology serves both outcome components simultaneously, but with independent leaf parameters for each component.** Each tree in the ensemble has one set of split rules (variable choices and cut values), but every leaf node carries multiple parameters:

**SharedForest (Normal/Probit hurdle):**
- Each leaf stores `mu` (mean), `tau` (precision), and `theta` (probit latent scale) -- see `/SharedForest/src/recbart.h`, the `Node` struct:
```cpp
// Leaf parameters
double mu;    // regression mean contribution
double tau;   // regression precision (heteroscedastic)
double theta; // probit classification contribution
```

**GammaForest (Gamma/Probit hurdle):**
- Each leaf stores `lambda` (Gamma rate) and `theta` (probit latent scale) -- see `/GammaForest/src/recbart.h`:
```cpp
// Leaf parameters
double lambda;  // gamma rate parameter contribution
double theta;   // probit classification contribution
```

In contrast, two independent forests would have completely separate tree structures for the binary and continuous components. With the shared forest, both components are forced to partition the covariate space in the same way. This is beneficial because:
- The binary component's larger sample (all observations) guides the split structure, which then also applies to the continuous component (only positive observations)
- Variable selection is shared -- the Dirichlet prior on splitting probabilities `s` reflects which variables matter to **both** components jointly
- The approach is especially powerful in high-dimensional sparse settings where variable selection is critical

### 2. How the Split Criterion Works for the Joint Hurdle

The split evaluation uses a **joint integrated marginal likelihood** that sums the log-likelihoods of both components across all leaf nodes. This is implemented in `Node::LogLT()` in `modelspecific.cpp`.

**SharedForest LogLT (Normal + Probit):**

For each leaf node, the likelihood has two additive terms:

**Regression component** (for observations with `delta=1`, i.e., positive values):
```cpp
// Likelihood for regression (Normal-NormalGamma conjugate)
if(n > 0.0) {
  out += 0.5 * sum_log_tau - n * M_LN_SQRT_2PI
    + 0.5 * std::log(kappa / (kappa + w))
    + R::lgammafn(a_tau + 0.5 * n)
    - (a_tau + 0.5 * n) * std::log(b_tau + 0.5*SSE + 0.5*kappa*w*Y_bar*Y_bar / (kappa+w))
    + a_tau * log(b_tau) - R::lgammafn(a_tau);
}
```

This is the log marginal likelihood after analytically integrating out `mu` and `tau` under a Normal-Gamma conjugate prior: `tau ~ Gamma(a_tau, b_tau)`, `mu | tau ~ Normal(0, 1/(kappa*tau))`.

**Classification component** (probit, for all observations in the binary outcome):
```cpp
// Likelihood for classification (Normal conjugate on latent Z)
if(n_Z > 0.0) {
  out += 0.5 * log(a / (n_Z + a)) - n_Z * M_LN_SQRT_2PI
    - 0.5 * (SSE_Z + n_Z * a * R_bar * R_bar / (n_Z + a));
}
```

This is the integrated marginal under `theta ~ Normal(0, sigma_theta^2)` after Albert-Chib data augmentation (the Z's are latent Gaussian variables).

The critical point: **both terms are summed into the same `out` variable.** When the Metropolis-Hastings step in `node_birth()` or `change_decision_rule()` evaluates a proposed split, it computes `LogLT` for the entire tree, which includes contributions from both the regression AND classification data at every leaf. A split is accepted/rejected based on the joint likelihood ratio.

From `mcmc.cpp`, the birth MH acceptance ratio:
```cpp
double ll_before = tree->LogLT(data);  // joint likelihood before split
// ... propose split ...
double ll_after = tree->LogLT(data);   // joint likelihood after split
double log_trans_prob = ll_after + p_backward - ll_before - p_forward;
if(log(unif_rand()) > log_trans_prob) {
    leaf->DeleteLeaves();  // reject
}
```

**GammaForest LogLT** replaces the Normal-Gamma regression piece with a Gamma-Gamma conjugate:
```cpp
if(n > 0.0) {
  out += n * shape * log_shape + l->ss.sum_log_v * shape
    - n * lgamshape + (shape - 1.0) * l->ss.sum_log_Y
    + a_lambda * logb - lgama
    + R::lgammafn(a_lambda + n * shape)
    - (a_lambda + n * shape) * log(b_lambda + shape * l->ss.sum_v_Y);
}
```
The probit classification piece is identical between the two packages.

### 3. Probit Data Augmentation (Albert-Chib Latent Variables)

The probit component uses the classic Albert & Chib (1993) data augmentation scheme. The latent variable `Z` is stored in `MyData::Z` and is initialized in the constructor:

```cpp
Z = arma::zeros<arma::vec>(delta.n_elem);
for(int i = 0; i < delta.n_elem; i++) {
  if(delta(i) == 0) {
    Z(i) = randnt(theta_hat(i), 1.0, R_NegInf, 0.0);  // truncated below 0
  } else {
    Z(i) = randnt(theta_hat(i), 1.0, 0.0, R_PosInf);   // truncated above 0
  }
}
```

The `UpdateZ()` function is called **once per MCMC iteration, outside the tree backfitting loop**. It uses an inverse-CDF method for numerically stable truncated normal sampling:

```cpp
void UpdateZ(MyData& data) {
  int N = data.Z.n_elem;
  for(int i = 0; i < N; i++) {
    double u = unif_rand();
    if(data.delta(i) == 0) {
      // delta=0: Z < 0 (truncated to negative half)
      data.Z(i) = -R::qnorm((1-u)*R::pnorm(theta_hat(i),0,1,1,0) + u, 0,1,1,0);
    } else {
      // delta=1: Z > 0 (truncated to positive half)
      data.Z(i) = R::qnorm((1-u)*R::pnorm(-theta_hat(i),0,1,1,0) + u, 0,1,1,0);
    }
    data.Z(i) = data.Z(i) + data.theta_hat(i);
  }
}
```

The MCMC main loop (in `recbart.cpp`) shows the ordering clearly:
```cpp
for(int i = 0; i < opts.num_burn; i++) {
    IterateGibbsWithS(forest, data, opts);  // tree topology + leaf params
    UpdateZ(data);                            // resample latent Z's given current theta_hat
}
```

Key design detail: the binary component uses a **separate covariate matrix `W`** from the continuous component's `X`. This allows different features to be used for the two components, though in practice they can be the same matrix. The `W` matrix can also have different rows than `X` -- the binary outcome applies to ALL observations while the continuous outcome only applies to the positive (`delta=1`) subset.

### 4. How Leaf Parameters Are Sampled for the Joint Model

Leaf parameter sampling happens in `Node::UpdateParams()`, called once per tree during the backfitting sweep. For each leaf:

**SharedForest Normal regression parameters (mu, tau):**
```cpp
if(l->ss.n > 0) {
    // Posterior for tau (precision): Gamma
    double a_up = hypers->a_tau + 0.5 * l->ss.n;
    double b_up = hypers->b_tau + 0.5 * SSE
        + 0.5 * kappa * w * Y_bar * Y_bar / (kappa + w);
    l->tau = R::rgamma(a_up, 1.0 / b_up);
    
    // Posterior for mu | tau: Normal
    double mu_up = l->ss.sum_v_Y / (w + kappa);
    double kappa_up = kappa + w;
    l->mu = mu_up + norm_rand() / sqrt(l->tau * kappa_up);
} else {
    // Prior draw when leaf has no continuous data
    l->tau = R::rgamma(hypers->a_tau, 1.0 / hypers->b_tau);
    l->mu = norm_rand() / sqrt(l->tau * hypers->kappa);
}
```

This is the standard Normal-Gamma conjugate update: sample tau from the marginal Gamma posterior, then mu conditionally from a Normal.

**Probit parameter (theta) -- same in both packages:**
```cpp
double theta_hat = l->ss.sum_Z / (l->ss.n_Z + a);   // a = 1/sigma_theta^2
double sigma_theta = pow(l->ss.n_Z + a, -0.5);
l->theta = theta_hat + norm_rand() * sigma_theta;
```

This is a Normal-Normal conjugate update using the latent Z residuals.

**GammaForest Gamma rate parameter (lambda):**
```cpp
double a_up = hypers->a_lambda + l->ss.n * hypers->shape;
double b_up = hypers->b_lambda + hypers->shape * l->ss.sum_v_Y;
l->lambda = R::rgamma(a_up, 1.0 / b_up);
```

Gamma-Gamma conjugate: the rate parameter has a Gamma prior and Gamma likelihood, yielding a Gamma posterior.

### 5. Sufficient Statistics Accumulated at Each Node

The `SuffStats` struct and the accumulation functions reveal exactly what information flows through the tree.

**SharedForest SuffStats:**
```cpp
struct SuffStats {
    double sum_v_Y;     // sum of tau_hat_i * (Y_i - mu_hat_i)    [precision-weighted residual sum]
    double sum_v_Y_sq;  // sum of tau_hat_i * (Y_i - mu_hat_i)^2  [precision-weighted squared residual]
    double sum_v;       // sum of tau_hat_i                        [total precision weight]
    double sum_log_v;   // sum of log(tau_hat_i)                   [for normalizing constant]
    double n;           // count of continuous observations in this leaf
    double sum_Z;       // sum of (Z_i - theta_hat_i)             [latent probit residual sum]
    double sum_Z_sq;    // sum of (Z_i - theta_hat_i)^2           [latent probit residual SSE]
    double n_Z;         // count of binary observations in this leaf
};
```

**GammaForest SuffStats:**
```cpp
struct SuffStats {
    double sum_v_Y;    // sum of lambda_hat_i * Y_i       [rate-weighted observation sum]
    double sum_log_Y;  // sum of log(Y_i)                 [for Gamma normalizing constant]
    double sum_log_v;  // sum of log(lambda_hat_i)         [for Gamma normalizing constant]
    double n;          // count of continuous observations
    double sum_Z;      // sum of (Z_i - theta_hat_i)      [probit residual sum]
    double sum_Z_sq;   // sum of (Z_i - theta_hat_i)^2    [probit residual SSE]
    double n_Z;        // count of binary observations
};
```

The accumulation happens recursively through the tree. From `AddSuffStat()` (continuous) and `AddSuffStatZ()` (probit), each observation contributes its sufficient statistics to the current node AND is routed to the appropriate child:

```cpp
void Node::AddSuffStat(const MyData& data, int i) {
    double Z = data.Y(i) - data.mu_hat(i);          // residual after other trees
    ss.sum_v   += data.tau_hat(i);                   // precision weight
    ss.sum_v_Y += Z * data.tau_hat(i);               // weighted residual
    ss.sum_v_Y_sq += Z * Z * data.tau_hat(i);        // weighted squared residual
    ss.sum_log_v += std::log(data.tau_hat(i));
    ss.n += 1.0;
    if(!is_leaf) {                                    // recurse to children
        if(data.X(i,var) <= val) left->AddSuffStat(data,i);
        else right->AddSuffStat(data,i);
    }
}

void Node::AddSuffStatZ(const MyData& data, int i) {
    double Z = data.Z(i) - data.theta_hat(i);        // latent probit residual
    ss.sum_Z += Z;
    ss.sum_Z_sq += Z * Z;
    ss.n_Z += 1.0;
    if(!is_leaf) {
        if(data.W(i,var) <= val) left->AddSuffStatZ(data,i);
        else right->AddSuffStatZ(data,i);
    }
}
```

Important: `UpdateSuffStat` iterates over **all** `X` rows for the continuous stats and **all** `W` rows for the probit stats. The continuous and binary data can have different sample sizes.

### 6. GammaForest Differences

The GammaForest makes these structural changes from SharedForest:

| Aspect | SharedForest | GammaForest |
|--------|-------------|-------------|
| **Continuous distribution** | Normal(mu, 1/tau) | Gamma(shape, shape*lambda) |
| **Leaf params (continuous)** | mu, tau (mean + precision) | lambda (rate only) |
| **Composition across trees** | mu additive, tau **multiplicative** | lambda **additive** (log-space equiv) |
| **Heteroscedasticity** | Yes (tau per leaf) | Via shape parameter (global) |
| **Sufficient stats (continuous)** | sum_v_Y, sum_v_Y_sq, sum_v, sum_log_v | sum_v_Y, sum_log_Y, sum_log_v |
| **Global variance param** | tau_0 (overall precision, updated via MH) | shape (Gamma shape, updated via slice sampler) |

The multiplicative tau composition in SharedForest is notable -- in `predict_reg()` for the forest:
```cpp
arma::mat predict_reg(std::vector<Node*> forest, arma::mat& X) {
    // ...
    out.col(1) = ones<vec>(X.n_rows);  // initialize tau to 1
    for(int n = 0; n < N; n++) {
        mat mutau = predict_reg(forest[n], X);
        out.col(0) = out.col(0) + mutau.col(0);  // mu: additive
        out.col(1) = out.col(1) % mutau.col(1);  // tau: elementwise MULTIPLY
    }
}
```

This means the overall precision for observation i is `tau_0 * prod_t(tau_t(x_i))` -- each tree contributes a multiplicative factor to the precision, making the heteroscedasticity model log-additive in precision space.

### 7. The Backfitting Mechanism

The shared-tree backfitting (`TreeBackfit` in `modelspecific.cpp`) processes one tree at a time:

```cpp
void TreeBackfit(std::vector<Node*>& forest, MyData& data, const Opts& opts) {
    double MH_BD = 0.7;
    for(int t = 0; t < hypers->num_trees; t++) {
        BackFit(forest[t], data);           // remove tree t's contribution
        // propose topology change (70% birth/death, 30% rule change)
        if(forest[t]->is_leaf || unif_rand() < MH_BD) {
            birth_death(forest[t], data);
        } else {
            change_decision_rule(forest[t], data);
        }
        forest[t]->UpdateParams(data);      // sample new leaf params
        Refit(forest[t], data);              // add tree t's contribution back
    }
}
```

`BackFit` removes the current tree's contribution from the running totals:
- For SharedForest: `mu_hat -= tree.mu`, `tau_hat /= tree.tau`, `theta_hat -= tree.theta`
- For GammaForest: `lambda_hat /= tree.lambda`, `theta_hat -= tree.theta`

`Refit` adds it back after the tree has been updated. The residuals (`data.mu_hat`, `data.tau_hat`, `data.theta_hat`) are the cumulative predictions of all OTHER trees -- standard BART backfitting, but operating simultaneously on all three parameter channels.

### Summary: Key Design Decisions for Hurdle BCF Implementation

1. **One tree topology, multiple leaf parameters.** The Node struct carries `(mu, tau, theta)` or `(lambda, theta)`. Splits are shared; leaf values are independent.

2. **Joint integrated marginal likelihood for splits.** `LogLT()` sums both components' integrated likelihoods. This is the mechanism that makes shared trees work -- a split must improve the JOINT fit.

3. **Separate covariate matrices allowed.** `X` for continuous, `W` for binary. They can differ in both columns and rows.

4. **Probit via Albert-Chib data augmentation.** Latent `Z` vector updated once per MCMC iteration (not inside tree loop). Standard truncated normal sampling.

5. **Sufficient statistics are the minimal set for conjugate updates.** For Normal: `(sum_v_Y, sum_v_Y_sq, sum_v, sum_log_v, n)`. For probit: `(sum_Z, sum_Z_sq, n_Z)`. For Gamma: `(sum_v_Y, sum_log_Y, sum_log_v, n)`.

6. **Backfitting operates on all parameter channels simultaneously.** BackFit/Refit adjust `mu_hat`, `tau_hat`, and `theta_hat` (or `lambda_hat` and `theta_hat`) together.

7. **Variable selection is shared.** The Dirichlet-distributed splitting probabilities `s` are updated using split counts across all trees, reflecting importance for both components.

