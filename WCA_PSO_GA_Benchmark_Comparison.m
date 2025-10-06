clear; clc; close all;
fprintf('=== Performance Evaluation of Optimization Algorithms ===\n');
fprintf('Water Cycle Algorithm vs PSO vs GA\n\n');

%% Set random seed for reproducibility
rng(42, 'twister'); % Fixed seed for reproducible results

%% Algorithm Parameters (As specified in methodology)
params.nPop = 50;        % Population size
params.MaxIt = 1000;     % Maximum iterations
params.nVar = 30;        % Problem dimension (30D as specified)
params.nRuns = 30;       % Number of independent runs

%% Benchmark Functions Setup
benchmarkFunctions = {'Sphere', 'Rastrigin', 'Rosenbrock', 'Ackley'};
searchRanges = [-5.12, 5.12; -5.12, 5.12; -2.048, 2.048; -32.768, 32.768];

%% Initialize Results Storage
results = struct();
algorithms = {'WCA', 'PSO', 'GA'};

%% Main Optimization Loop
totalTime = tic;
for funcIdx = 1:length(benchmarkFunctions)
    funcName = benchmarkFunctions{funcIdx};
    params.VarMin = searchRanges(funcIdx, 1);
    params.VarMax = searchRanges(funcIdx, 2);
    
    fprintf('Testing %s Function (Dimension: %d)...\n', funcName, params.nVar);
    
    for algIdx = 1:length(algorithms)
        algorithm = algorithms{algIdx};
        fprintf('  Running %s... ', algorithm);
        
        bestFitness = zeros(params.nRuns, 1);
        convergence = zeros(params.MaxIt, params.nRuns);
        computationTime = zeros(params.nRuns, 1);
        convergenceSpeed = zeros(params.nRuns, 1); % Store convergence speed
        
        for run = 1:params.nRuns
            runTime = tic;
            switch algorithm
                case 'WCA'
                    [bestSol, bestCost, convergence_curve] = WCA_algorithm(...
                        @(x) benchmark_func(x, funcName), params);
                case 'PSO'
                    [bestSol, bestCost, convergence_curve] = PSO_algorithm(...
                        @(x) benchmark_func(x, funcName), params);
                case 'GA'
                    [bestSol, bestCost, convergence_curve] = GA_algorithm(...
                        @(x) benchmark_func(x, funcName), params);
            end
            computationTime(run) = toc(runTime);
            
            bestFitness(run) = bestCost;
            convergence(1:length(convergence_curve), run) = convergence_curve;
            
            % Calculate convergence speed (iterations to reach threshold)
            threshold = 1e-6; % Convergence threshold
            conv_speed_idx = find(convergence_curve <= threshold, 1);
            if isempty(conv_speed_idx)
                convergenceSpeed(run) = params.MaxIt; % Didn't converge
            else
                convergenceSpeed(run) = conv_speed_idx;
            end
        end
        
        % Store results
        results.(funcName).(algorithm).Best = min(bestFitness);
        results.(funcName).(algorithm).Mean = mean(bestFitness);
        results.(funcName).(algorithm).Std = std(bestFitness);
        results.(funcName).(algorithm).Worst = max(bestFitness);
        results.(funcName).(algorithm).Convergence = mean(convergence, 2);
        results.(funcName).(algorithm).Time = mean(computationTime);
        results.(funcName).(algorithm).AllFitness = bestFitness;
        results.(funcName).(algorithm).ConvergenceSpeed = mean(convergenceSpeed);
        
        fprintf('Completed! (Best: %.2e, Time: %.2f sec, ConvSpeed: %.0f iter)\n', ...
            results.(funcName).(algorithm).Best, ...
            results.(funcName).(algorithm).Time, ...
            results.(funcName).(algorithm).ConvergenceSpeed);
    end
    fprintf('\n');
end

totalSimulationTime = toc(totalTime);
fprintf('Total simulation time: %.2f minutes\n', totalSimulationTime/60);

%% Generate Results and Visualizations
display_comparative_results(results, benchmarkFunctions, algorithms);
plot_convergence_analysis(results, benchmarkFunctions, algorithms);
plot_convergence_speed_analysis(results, benchmarkFunctions, algorithms); % New visualization
create_comprehensive_performance_table(results, benchmarkFunctions, algorithms); % Enhanced ranking
plot_statistical_comparison(results, benchmarkFunctions, algorithms);

fprintf('\n=== All Simulations Completed Successfully ===\n');

%% Water Cycle Algorithm Implementation
function [bestSolution, bestCost, convergence_curve] = WCA_algorithm(costFunction, params)
    % Water Cycle Algorithm - Based on Eskandar et al. (2012)
    
    nPop = params.nPop;
    MaxIt = params.MaxIt;
    nVar = params.nVar;
    VarMin = params.VarMin;
    VarMax = params.VarMax;
    
    % WCA Parameters from methodology - IMPROVED evaporation condition
    Nsr = 4;                    % Number of rivers
    Nstream = nPop - Nsr - 1;   % Number of streams
    dmax = 1e-6;                % IMPROVED: More practical evaporation threshold
    dmax_initial = dmax;        % Store initial value for adaptive decrease
    C = 2;                      % Flow coefficient
    
    % Initialize population
    pop = struct('Position', {}, 'Cost', {});
    for i = 1:nPop
        pop(i).Position = unifrnd(VarMin, VarMax, [1, nVar]);
        pop(i).Cost = costFunction(pop(i).Position);
    end
    
    % Sort and classify population
    [~, idx] = sort([pop.Cost]);
    pop = pop(idx);
    
    sea = pop(1);
    rivers = pop(2:Nsr+1);
    streams = pop(Nsr+2:end);
    
    convergence_curve = zeros(MaxIt, 1);
    
    % Main WCA loop
    for it = 1:MaxIt
        % Streams flow to rivers
        for i = 1:length(streams)
            river_idx = randi([1, Nsr]);
            stream_pos = streams(i).Position;
            river_pos = rivers(river_idx).Position;
            
            % Update stream position
            new_pos = stream_pos + rand * C * (river_pos - stream_pos);
            new_pos = max(min(new_pos, VarMax), VarMin);
            
            streams(i).Position = new_pos;
            streams(i).Cost = costFunction(new_pos);
        end
        
        % Rivers flow to sea
        for i = 1:length(rivers)
            river_pos = rivers(i).Position;
            sea_pos = sea.Position;
            
            % Update river position
            new_pos = river_pos + rand * C * (sea_pos - river_pos);
            new_pos = max(min(new_pos, VarMax), VarMin);
            
            rivers(i).Position = new_pos;
            rivers(i).Cost = costFunction(new_pos);
        end
        
        % IMPROVED: Evaporation condition with adaptive threshold
        for i = 1:length(rivers)
            if norm(rivers(i).Position - sea.Position) < dmax
                % Create new streams for exploration
                for j = 1:2
                    new_stream.Position = unifrnd(VarMin, VarMax, [1, nVar]);
                    new_stream.Cost = costFunction(new_stream.Position);
                    if length(streams) < Nstream
                        streams = [streams, new_stream];
                    end
                end
            end
        end
        
        % Adaptive evaporation threshold decrease
        dmax = dmax_initial - (dmax_initial / MaxIt) * it;
        
        % Ensure population size remains constant
        if length(streams) > Nstream
            [~, idx] = sort([streams.Cost]);
            streams = streams(idx(1:Nstream));
        end
        
        % Combine and sort population
        combined_pop = [sea, rivers, streams];
        [~, idx] = sort([combined_pop.Cost]);
        combined_pop = combined_pop(idx);
        
        % Re-classify
        sea = combined_pop(1);
        rivers = combined_pop(2:min(Nsr+1, length(combined_pop)));
        streams = combined_pop(min(Nsr+2, length(combined_pop)):end);
        
        convergence_curve(it) = sea.Cost;
    end
    
    bestSolution = sea.Position;
    bestCost = sea.Cost;
end

%% Particle Swarm Optimization Implementation
function [bestSolution, bestCost, convergence_curve] = PSO_algorithm(costFunction, params)
    % PSO Algorithm - Based on Kennedy & Eberhart (1995)
    
    nPop = params.nPop;
    MaxIt = params.MaxIt;
    nVar = params.nVar;
    VarMin = params.VarMin;
    VarMax = params.VarMax;
    
    % PSO Parameters from methodology
    w = 0.729;        % Inertia weight
    c1 = 1.494;       % Cognitive coefficient
    c2 = 1.494;       % Social coefficient
    
    % Initialize particles
    particles = struct('Position', {}, 'Velocity', {}, 'Cost', {}, 'Best', {});
    GlobalBest.Cost = inf;
    
    for i = 1:nPop
        particles(i).Position = unifrnd(VarMin, VarMax, [1, nVar]);
        particles(i).Velocity = zeros(1, nVar);
        particles(i).Cost = costFunction(particles(i).Position);
        particles(i).Best.Position = particles(i).Position;
        particles(i).Best.Cost = particles(i).Cost;
        
        if particles(i).Best.Cost < GlobalBest.Cost
            GlobalBest = particles(i).Best;
        end
    end
    
    convergence_curve = zeros(MaxIt, 1);
    
    % PSO main loop
    for it = 1:MaxIt
        for i = 1:nPop
            % Update velocity
            r1 = rand(1, nVar);
            r2 = rand(1, nVar);
            particles(i).Velocity = w * particles(i).Velocity + ...
                c1 * r1 .* (particles(i).Best.Position - particles(i).Position) + ...
                c2 * r2 .* (GlobalBest.Position - particles(i).Position);
            
            % Update position
            particles(i).Position = particles(i).Position + particles(i).Velocity;
            particles(i).Position = max(min(particles(i).Position, VarMax), VarMin);
            
            % Evaluate
            particles(i).Cost = costFunction(particles(i).Position);
            
            % Update personal best
            if particles(i).Cost < particles(i).Best.Cost
                particles(i).Best.Position = particles(i).Position;
                particles(i).Best.Cost = particles(i).Cost;
                
                % Update global best
                if particles(i).Best.Cost < GlobalBest.Cost
                    GlobalBest = particles(i).Best;
                end
            end
        end
        convergence_curve(it) = GlobalBest.Cost;
    end
    
    bestSolution = GlobalBest.Position;
    bestCost = GlobalBest.Cost;
end

%% Genetic Algorithm Implementation - IMPROVED with Gaussian Mutation
function [bestSolution, bestCost, convergence_curve] = GA_algorithm(costFunction, params)
    % Genetic Algorithm - Based on Goldberg (1989)
    % IMPROVED: Now uses Gaussian mutation as specified in methodology
    
    nPop = params.nPop;
    MaxIt = params.MaxIt;
    nVar = params.nVar;
    VarMin = params.VarMin;
    VarMax = params.VarMax;
    
    % GA Parameters from methodology
    pc = 0.8;        % Crossover fraction
    pm = 0.1;        % Mutation rate
    sigma = 0.1 * (VarMax - VarMin); % Standard deviation for Gaussian mutation
    
    % Initialize population
    pop = struct('Position', {}, 'Cost', {});
    for i = 1:nPop
        pop(i).Position = unifrnd(VarMin, VarMax, [1, nVar]);
        pop(i).Cost = costFunction(pop(i).Position);
    end
    
    [~, idx] = sort([pop.Cost]);
    pop = pop(idx);
    BestSol = pop(1);
    
    convergence_curve = zeros(MaxIt, 1);
    
    % GA main loop
    for it = 1:MaxIt
        % Create new population through selection, crossover, and mutation
        new_pop = repmat(struct('Position', [], 'Cost', []), nPop, 1);
        
        % Elitism: keep the best solution
        new_pop(1) = BestSol;
        
        % Generate rest of population
        for k = 2:nPop
            % Tournament selection
            parent1_idx = tournament_selection(pop, 3);
            parent2_idx = tournament_selection(pop, 3);
            parent1 = pop(parent1_idx);
            parent2 = pop(parent2_idx);
            
            % Crossover (Single point)
            if rand < pc
                crossover_point = randi([1, nVar-1]);
                child.Position = [parent1.Position(1:crossover_point), ...
                                 parent2.Position(crossover_point+1:end)];
            else
                child.Position = parent1.Position;
            end
            
            % IMPROVED: Gaussian mutation as specified in methodology
            for j = 1:nVar
                if rand < pm
                    % Gaussian mutation with mean = current value
                    child.Position(j) = child.Position(j) + sigma * randn;
                end
            end
            
            % Apply bounds
            child.Position = max(min(child.Position, VarMax), VarMin);
            child.Cost = costFunction(child.Position);
            
            new_pop(k) = child;
        end
        
        % Update population
        pop = new_pop;
        [~, idx] = sort([pop.Cost]);
        pop = pop(idx);
        BestSol = pop(1);
        
        convergence_curve(it) = BestSol.Cost;
    end
    
    bestSolution = BestSol.Position;
    bestCost = BestSol.Cost;
end

%% Tournament selection helper function for GA
function selected_idx = tournament_selection(pop, tournament_size)
    nPop = length(pop);
    candidates = randi([1, nPop], 1, tournament_size);
    [~, best_idx] = min([pop(candidates).Cost]);
    selected_idx = candidates(best_idx);
end

%% Benchmark Functions
function z = benchmark_func(x, funcName)
    n = length(x);
    
    switch funcName
        case 'Sphere'
            z = sum(x.^2);
            
        case 'Rastrigin'
            z = 10*n + sum(x.^2 - 10*cos(2*pi*x));
            
        case 'Rosenbrock'
            z = 0;
            for i = 1:n-1
                z = z + 100*(x(i+1) - x(i)^2)^2 + (x(i) - 1)^2;
            end
            
        case 'Ackley'
            z = -20*exp(-0.2*sqrt(sum(x.^2)/n)) - ...
                exp(sum(cos(2*pi*x))/n) + 20 + exp(1);
    end
end

%% Results Display Functions
function display_comparative_results(results, functions, algorithms)
    fprintf('\n\n=== COMPREHENSIVE COMPARATIVE RESULTS (30-Dimensional Problems) ===\n\n');
    fprintf('%-12s %-8s %-12s %-12s %-12s %-12s %-10s %-12s\n', ...
        'Function', 'Algorithm', 'Best', 'Mean', 'Worst', 'Std', 'Time(s)', 'ConvSpeed');
    fprintf('%s\n', repmat('-', 1, 130));
    
    for f = 1:length(functions)
        func = functions{f};
        for a = 1:length(algorithms)
            alg = algorithms{a};
            r = results.(func).(alg);
            fprintf('%-12s %-8s %-12.2e %-12.2e %-12.2e %-12.2e %-10.2f %-12.0f\n', ...
                func, alg, r.Best, r.Mean, r.Worst, r.Std, r.Time, r.ConvergenceSpeed);
        end
        fprintf('%s\n', repmat('-', 1, 130));
    end
end

function plot_convergence_analysis(results, functions, algorithms)
    figure('Position', [100, 100, 1400, 1000]);
    
    colors = ['b', 'r', 'g'];
    styles = {'-', '--', ':'};
    
    for f = 1:length(functions)
        subplot(2, 2, f);
        func = functions{f};
        
        for a = 1:length(algorithms)
            alg = algorithms{a};
            conv_data = results.(func).(alg).Convergence;
            semilogy(1:length(conv_data), conv_data, ...
                [colors(a) styles{a}], 'LineWidth', 2);
            hold on;
        end
        
        title(sprintf('%s Function - Convergence Analysis', func), 'FontSize', 12, 'FontWeight', 'bold');
        xlabel('Iteration');
        ylabel('Best Fitness (log scale)');
        legend(algorithms, 'Location', 'northeast');
        grid on;
    end
    
    sgtitle('Convergence Characteristics of Optimization Algorithms', 'FontSize', 14, 'FontWeight', 'bold');
end

%% NEW: Convergence Speed Analysis Visualization
function plot_convergence_speed_analysis(results, functions, algorithms)
    figure('Position', [150, 150, 1200, 800]);
    
    % Prepare data for bar chart
    speed_data = zeros(length(functions), length(algorithms));
    time_data = zeros(length(functions), length(algorithms));
    
    for f = 1:length(functions)
        func = functions{f};
        for a = 1:length(algorithms)
            alg = algorithms{a};
            speed_data(f, a) = results.(func).(alg).ConvergenceSpeed;
            time_data(f, a) = results.(func).(alg).Time;
        end
    end
    
    % Plot convergence speed
    subplot(1, 2, 1);
    bar(speed_data);
    title('Convergence Speed (Iterations to Reach 1e-6)', 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('Benchmark Function');
    ylabel('Iterations');
    set(gca, 'XTickLabel', functions);
    legend(algorithms, 'Location', 'northeast');
    grid on;
    
    % Plot computation time
    subplot(1, 2, 2);
    bar(time_data);
    title('Computation Time per Run', 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('Benchmark Function');
    ylabel('Time (seconds)');
    set(gca, 'XTickLabel', functions);
    legend(algorithms, 'Location', 'northeast');
    grid on;
    
    sgtitle('Convergence Speed and Computational Efficiency Analysis', 'FontSize', 14, 'FontWeight', 'bold');
end

%% ENHANCED: Comprehensive Performance Ranking with Multiple Metrics
function create_comprehensive_performance_table(results, functions, algorithms)
    fprintf('\n\n=== COMPREHENSIVE PERFORMANCE RANKING SUMMARY ===\n\n');
    
    for f = 1:length(functions)
        func = functions{f};
        fprintf('%s FUNCTION:\n', upper(func));
        
        % Collect multiple performance metrics
        means = zeros(1, length(algorithms));
        stds = zeros(1, length(algorithms));
        times = zeros(1, length(algorithms));
        speeds = zeros(1, length(algorithms));
        
        for a = 1:length(algorithms)
            alg = algorithms{a};
            r = results.(func).(alg);
            means(a) = r.Mean;
            stds(a) = r.Std;
            times(a) = r.Time;
            speeds(a) = r.ConvergenceSpeed;
        end
        
        % Normalize metrics for combined ranking
        norm_means = (means - min(means)) / (max(means) - min(means));
        norm_stds = (stds - min(stds)) / (max(stds) - min(stds));
        norm_times = (times - min(times)) / (max(times) - min(times));
        norm_speeds = (speeds - min(speeds)) / (max(speeds) - min(speeds));
        
        % Combined score (lower is better)
        combined_scores = norm_means + 0.5 * norm_stds + 0.3 * norm_times + 0.2 * norm_speeds;
        
        % Rank algorithms based on combined performance
        [~, rank_idx] = sort(combined_scores);
        ranks = zeros(1, length(algorithms));
        for a = 1:length(algorithms)
            ranks(rank_idx == a) = a;
        end
        
        fprintf('Rank | Algorithm | Mean Fitness  | Std Dev    | Time(s) | ConvSpeed | Combined Score\n');
        fprintf('-----|-----------|--------------|------------|---------|-----------|---------------\n');
        for a = 1:length(algorithms)
            fprintf('%4d | %-9s | %-12.2e | %-10.2e | %-7.2f | %-9.0f | %-13.4f\n', ...
                ranks(a), algorithms{a}, means(a), stds(a), times(a), speeds(a), combined_scores(a));
        end
        fprintf('\n');
    end
end

function plot_statistical_comparison(results, functions, algorithms)
    figure('Position', [200, 200, 1200, 800]);
    
    % Prepare data for box plot
    all_data = [];
    group_labels = {};
    
    for f = 1:length(functions)
        func = functions{f};
        for a = 1:length(algorithms)
            alg = algorithms{a};
            % Use actual data from runs
            fitness_data = results.(func).(alg).AllFitness;
            all_data = [all_data; fitness_data];
            
            % Create group labels
            for i = 1:length(fitness_data)
                group_labels{end+1} = sprintf('%s-%s', func(1:3), alg);
            end
        end
    end
    
    % Convert to categorical array
    groups = categorical(group_labels);
    
    % Plot using boxchart
    boxchart(groups, all_data);
    ylabel('Fitness Value');
    title('Statistical Performance Comparison Across All Functions', 'FontSize', 14, 'FontWeight', 'bold');
    grid on;
    set(gca, 'YScale', 'log');
    rotateXLabels(gca, 45);
end

function rotateXLabels(ax, angle)
    % Rotate x-axis labels
    xlabels = get(ax, 'XTickLabel');
    if isempty(xlabels)
        xlabels = get(ax, 'XTick');
        xlabels = arrayfun(@num2str, xlabels, 'UniformOutput', false);
    end
    
    set(ax, 'XTickLabel', '');
    x = get(ax, 'XTick');
    y = get(ax, 'YTick');
    ypos = y(1) - (y(end)-y(1))*0.1;
    
    for i = 1:length(x)
        text(x(i), ypos, xlabels{i}, 'Rotation', angle, ...
            'HorizontalAlignment', 'right', 'FontSize', 8);
    end
end