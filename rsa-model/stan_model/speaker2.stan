data {
  int<lower=0> N;         // number of states
  int<lower=0> K;         // number of utterances
  int u_freq[N, K];       // frequency counts
  real P_L0[K, N];        // L0 P(s|u)
  real V_L0[K];           // mapping state to social value
  int J;                  // dimension of utility weighting
  int M;                  // number of possible projected phi
  real possible_phi[M];   // list of values for the possible projected phi
  vector[N] state_value;  // state values
}
parameters {
  real<lower=0, upper=20> alpha;
  real<lower=0, upper=1> phi;
  simplex[J] weight;
}
transformed parameters {
  vector[K] S1_u_prob[M, N];
  real L1_state_phi_prob[K, N, M];
  vector[N] L1_state_prob[K];
  vector[K] S2_u_prob[N];
  //real V_L1[K];
  real U_pre[K];
  real S1_u_marginal_prob[K];
  vector[K] S1_u_prob_given_phi[N]; // utterance dist given the projected continuous phi

  for (m in 1:M){
    for (n in 1:N){
      for (k in 1:K){
        S1_u_prob[m, n, k] = alpha*(possible_phi[m]*log(P_L0[k, n]) + (1 - possible_phi[m])*V_L0[k]);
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
        L1_state_phi_prob[k, n, m] = S1_u_prob[m, n, k]/S1_u_marginal_prob[k];
      }
    }
  }

  for (k in 1:K){
    for (n in 1:N){
      L1_state_prob[k, n] = sum(L1_state_phi_prob[k, n]);
    }
  }

  //for (k in 1:K){
  //  real V_L1_sum = 0;
  //  for (n in 1:N){
  //    V_L1_sum += L1_state_prob[k, n]*n;
  //  }
  //  V_L1[k] = V_L1_sum;
  //}

  // approximate U_pre
  for (n in 1:N){
    for (k in 1:K){
      S1_u_prob_given_phi[n, k] = alpha*(phi*log(P_L0[k, n]) + (1 - phi)*V_L0[k]);
    }
    S1_u_prob_given_phi[n] = softmax(S1_u_prob_given_phi[n]);
  }

  for (k in 1:K){
    real phi_u_marginal = 0;
    for (n in 1:N){
      phi_u_marginal += S1_u_prob_given_phi[n, k];
    }
    U_pre[k] = log(phi_u_marginal) - log(S1_u_marginal_prob[k]);
  }

  for (n in 1:N){
    for (k in 1:K){
      S2_u_prob[n, k] = alpha*(weight[1]*log(L1_state_prob[k, n]) + weight[2]*dot_product(state_value, L1_state_prob[k]) + weight[3]*U_pre[k]);
    }
    S2_u_prob[n] = softmax(S2_u_prob[n]);
  }

}
model {
  for (n in 1:N){
    u_freq[n] ~ multinomial(S2_u_prob[n]);
  }  
}
generated quantities {
  real log_lh = 0;
  for (n in 1:N){
    log_lh += multinomial_lpmf(u_freq[n] | S2_u_prob[n]);
  }
}

