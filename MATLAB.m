% Hierarchical Tikhonov Regularization for Nonlinear Inverse Problems
% Reproduces the numerical results and figures.
% Authors: Adane Akate & Emoke Imre
clear; clc; close all;

%% 1. Define the fine grid and true solution
N_fine = 400;
x_fine = linspace(0, 1, N_fine)';
dx = x_fine(2) - x_fine(1);

% True parameter and exact forward operator evaluation
q_true = sin(2 * pi * x_fine);
y_exact = compute_forward_op(q_true, x_fine);

%% 2. Add synthetic Gaussian noise
noise_level = 0.01;
rng(42); % Fix seed for reproducibility
noise_vec = noise_level * norm(y_exact) * randn(N_fine, 1) / norm(randn(N_fine, 1));
y_noisy = y_exact + noise_vec;

%% 3. Define hierarchical grids (Level 1: Coarse, Level 2: Fine)
N1 = 40;  x1 = linspace(0, 1, N1)';
N2 = 80;  x2 = linspace(0, 1, N2)';

% Interpolate noisy data to the coarser grids
y1_noisy = interp1(x_fine, y_noisy, x1, 'linear');
y2_noisy = interp1(x_fine, y_noisy, x2, 'linear');

%% 4. Level 1: Standard Tikhonov Regularization
alpha1 = 1e-2;
lambda1 = 0; % No coupling at level 1
q0 = zeros(N1, 1);

% Define residual for lsqnonlin
res1 = @(q) [compute_forward_op(q, x1) - y1_noisy; sqrt(alpha1)*(q - q0)];
opts = optimoptions('lsqnonlin', 'Display', 'off', 'Algorithm', 'trust-region-reflective');
q1_est = lsqnonlin(res1, q0, [], [], opts);

%% 5. Level 2: Hierarchical Tikhonov with coupling
alpha2 = 1e-2;
lambda2 = 1.0; 

% Prolongate Level 1 estimate to Level 2 grid to use as initial guess
q1_prolonged = interp1(x1, q1_est, x2, 'linear');

% Define residual for Level 2 (includes coupling penalty)
res2 = @(q) [compute_forward_op(q, x2) - y2_noisy; ...
             sqrt(alpha2)*(q - 0); ...
             sqrt(alpha2 * lambda2)*(q - q1_prolonged)];
             
q2_est = lsqnonlin(res2, q1_prolonged, [], [], opts);

%% 6. Compute reconstruction errors (discrete L2 norm)
q_true1 = sin(2 * pi * x1);
q_true2 = sin(2 * pi * x2);

e0 = sqrt(dx) * norm(q0 - q_true1);
e1 = sqrt(dx) * norm(q1_est - q_true1);
e2 = sqrt(dx) * norm(q2_est - q_true2);

%% 7. Estimate discretization errors (eta_j)
y1_true = compute_forward_op(q_true1, x1);
y2_true = compute_forward_op(q_true2, x2);

y1_interp = interp1(x1, y1_true, x_fine, 'linear');
y2_interp = interp1(x2, y2_true, x_fine, 'linear');

eta1 = norm(y1_interp - y_exact) / norm(y_exact);
eta2 = norm(y2_interp - y_exact) / norm(y_exact);

%% 8. Verify the theoretical stability bound
% Constants derived from the proof theorem
C1 = 75; 
C2 = 120;
rho = 0.5; % Contraction factor (2 * gamma_j)

RHS1 = rho * e0 + C1 * noise_level + C2 * eta1;
RHS2 = rho * e1 + C1 * noise_level + C2 * eta2;

fprintf('--- Stability Bound Verification ---\n');
fprintf('Level 1: e1 = %.4e <= RHS1 = %.4e  (Valid: %d)\n', e1, RHS1, e1 <= RHS1);
fprintf('Level 2: e2 = %.4e <= RHS2 = %.4e  (Valid: %d)\n', e2, RHS2, e2 <= RHS2);
fprintf('------------------------------------\n');
%% 9. Generate the  figure
figure('Position', [100, 100, 800, 600], 'Color', 'w');

% Top panel: Reconstructions
subplot(2, 1, 1);
plot(x_fine, q_true, 'k-', 'LineWidth', 1.5); hold on;
plot(x1, q1_est, 'ro', 'MarkerSize', 4, 'MarkerFaceColor', 'r');
plot(x2, q2_est, 'bx', 'MarkerSize', 4);
hold off;
xlabel('x', 'FontSize', 11);
ylabel('q(x)', 'FontSize', 11);
title('Hierarchical Tikhonov Reconstructions', 'FontSize', 12, 'FontWeight', 'bold');
legend('True q^*', 'Level 1 (N=40)', 'Level 2 (N=80)', 'Location', 'best');
grid on;

% Bottom panel: Error propagation
subplot(2, 1, 2);
bar([0, 1, 2], [e0, e1, e2], 0.6, 'FaceColor', [0.2 0.6 0.8]); hold on;
plot([1, 1], [0, RHS1], 'r--', 'LineWidth', 1.5);
plot([2, 2], [0, RHS2], 'r--', 'LineWidth', 1.5);
hold off;

% Annotate bars
text(0, e0*1.05, sprintf('%.1e', e0), 'HorizontalAlignment', 'center', 'FontSize', 9);
text(1, e1*1.05, sprintf('%.1e', e1), 'HorizontalAlignment', 'center', 'FontSize', 9);
text(2, e2*1.05, sprintf('%.1e', e2), 'HorizontalAlignment', 'center', 'FontSize', 9);

set(gca, 'XTick', [0, 1, 2], 'XTickLabel', {'Prior (0)', 'Level 1', 'Level 2'});
xlabel('Hierarchy Level', 'FontSize', 11);
ylabel('Reconstruction Error e_j', 'FontSize', 11);
title('Level-wise Errors vs. Theoretical Bounds', 'FontSize', 12, 'FontWeight', 'bold');
legend('Computed Error', 'Theoretical Bound', 'Location', 'northwest');
grid on;
%% --- Local Helper Function ---
function y = compute_forward_op(q, x)
    % Discrete approximation of the nonlinear integral operator:
    % F(q)(x) = \int_0^1 exp(q(s)) * exp(-|x - s|) ds
    dx = x(2) - x(1);
    [X1, X2] = meshgrid(x, x);
    K = exp(-abs(X1 - X2));
    y = K * (exp(q) * dx);
end