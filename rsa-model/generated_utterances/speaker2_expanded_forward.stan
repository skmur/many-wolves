data {
  int<lower=0> N;         // number of states
  int<lower=0> K;         // number of utterances (now variable, e.g. 25 per scenario)
  array[K, N] real P_L0;  // L0 P(s|u) - literal semantics from expanded utterances
  array[K] real V_L0;     // mapping utterance to social value
  int J;                  // dimension of utility weighting (3)
  int M;                  // number of possible projected phi
  array[M] real possible_phi;   // list of values for the possible projected phi
  vector[N] state_value;  // state values

  // Fixed parameters from MAP estimates
  real<lower=0, upper=20> alpha_fixed;
  real<lower=0, upper=1> phi_fixed;
  simplex[J] weight_fixed;
}
transformed data {
  // Use fixed parameters instead of sampling
  real alpha = alpha_fixed;
  real phi = phi_fixed;
  simplex[J] weight = weight_fixed;
}
parameters {
  // No parameters to estimate - this is a forward pass only
}
transformed parameters {
  array[M, N] vector[K] S1_u_prob;
  array[K, N, M] real L1_state_phi_prob;
  array[K] vector[N] L1_state_prob;
  array[N] vector[K] S2_u_prob;
  array[K] real U_pre;
  array[K] real S1_u_marginal_prob;
  array[N] vector[K] S1_u_prob_given_phi; // utterance dist given the projected continuous phi

  for (m in 1:M){
    for (n in 1:N){
      for (k in 1:K){
        S1_u_prob[m, n, k] = alpha*(possible_phi[m]*log(P_L0[k, n] + 1e-10) + (1 - possible_phi[m])*V_L0[k]);
      }
      S1_u_prob[m, n] = softmax(S1_u_prob[m, n]);
    }
  }

  for (k in 1:K){
    S1_u_marginal_prob[k] = 0;
    for (n in 1:N){
      for (m in 1:M){
        S1_u_marginal_prob[k] += S1_u_prob[m, n, k];
      }
    }

    for (n in 1:N){
      for (m in 1:M){
        L1_state_phi_prob[k, n, m] = S1_u_prob[m, n, k]/(S1_u_marginal_prob[k] + 1e-10);
      }
    }
  }

  for (k in 1:K){
    for (n in 1:N){
      L1_state_prob[k, n] = sum(L1_state_phi_prob[k, n]);
    }
  }

  // approximate U_pre
  for (n in 1:N){
    for (k in 1:K){
      S1_u_prob_given_phi[n, k] = alpha*(phi*log(P_L0[k, n] + 1e-10) + (1 - phi)*V_L0[k]);
    }
    S1_u_prob_given_phi[n] = softmax(S1_u_prob_given_phi[n]);
  }

  for (k in 1:K){
    real phi_u_marginal = 0;
    for (n in 1:N){
      phi_u_marginal += S1_u_prob_given_phi[n, k];
    }
    U_pre[k] = log(phi_u_marginal + 1e-10) - log(S1_u_marginal_prob[k] + 1e-10);
  }

  for (n in 1:N){
    for (k in 1:K){
      S2_u_prob[n, k] = alpha*(weight[1]*log(L1_state_prob[k, n] + 1e-10) + weight[2]*dot_product(state_value, L1_state_prob[k]) + weight[3]*U_pre[k]);
    }
    S2_u_prob[n] = softmax(S2_u_prob[n]);
  }

}
model {
  // No sampling - this is just for forward pass computation
}
generated quantities {
  // Output the predicted distributions for each state
  // These can be compared with the ground truth LLM utterance distributions
  array[N] vector[K] predicted_dist;

  for (n in 1:N){
    predicted_dist[n] = S2_u_prob[n];
  }
}