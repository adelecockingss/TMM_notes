%% Load data
files  = {'families_crossings.xlsx', 'individuals_crossing.xlsx'};
ranges = {'B5:B75', 'B4:B74'};
names  = {'Families', 'Individuals'};


% repeating method for both videos
for video = 1:2
fprintf('\n========== %s ==========\n', names{video});   % [NEW] label the printed output on its own line

t = round(readmatrix(files{video}, 'Range', ranges{video}), 1);
timeseries = diff(t)';
n = length(timeseries);

%% Time series decomposition (original)
figure('Position', [100 100 750 950]);
sgtitle(names{video});
subplot(4,1,1);
plot(timeseries, 'LineWidth', 1.5);
title('Original Time Series');
ylabel('time interval (s)');

%% TREND COMPONENT
% Using a moving average filter to estimate the trend component
window_size = 10;
trend_component = movmean(timeseries, window_size);
detrended = timeseries - trend_component;
subplot(4,1,2);
plot(trend_component, 'LineWidth', 1.5);
title('Trend Component');
ylabel('time interval (s)');

%% SEASONAL COMPONENT
window_size2 = 4;
seasonal_component = detrended(1:window_size2);
for i = 2:floor(n/window_size2)
    seasonal_component = seasonal_component + detrended(((i-1)*window_size2+1):(i*window_size2));
end
seasonal_component = seasonal_component/floor(n/window_size2);
seasonal_component = repmat(seasonal_component, 1, ceil(n/window_size2));
% 70 not a multiple of 4
seasonal_component = seasonal_component(1:n); % Trim to match time series length
subplot(4,1,3); %plot
plot(seasonal_component, 'LineWidth', 1.5);
title('Seasonal Component');
ylabel('time interval (s)');   % [CHANGED p.11]

%% RESIDUAL (RANDOM) COMPONENT
residual_component = timeseries - trend_component - seasonal_component;
subplot(4,1,4); %plot
plot(residual_component, 'LineWidth', 1.5);
title('Residual Component');
xlabel('interval number');
ylabel('time interval (s)');

%% Share of the variation explained by each component
fprintf('Variance share: trend %.1f%%, seasonal %.1f%%, residual %.1f%%\n', ...
    100*var(trend_component)/var(timeseries), ...
    100*var(seasonal_component)/var(timeseries), ...
    100*var(residual_component)/var(timeseries));
fprintf('Seasonal amplitude: %.3f s, residual std: %.3f s\n', ...
    max(abs(seasonal_component)), std(residual_component));

%% Split the data into training and test sets (70% / 30%)
train_size = round(0.7 * n);
test_size = n - train_size;
train_data = timeseries(1:train_size);
test_data = timeseries(train_size+1:end);

% Plot original time series
figure('Position', [100 100 750 950]);
sgtitle([names{video} ': closed loop forecasts']);
subplot(4,1,1);
plot(timeseries, 'LineWidth', 1.5);
title('Original Time Series (all 70 intervals)');
ylabel('time interval (s)');

%% ARIMA(0,0,0) Model to training data
model_000 = arima(0, 0, 0);
fit_000 = estimate(model_000, train_data');
% Generate forecast from ARIMA(0,0,0) model
[forecast_000, ~] = forecast(fit_000, test_size, 'Y0', train_data');
subplot(4,1,2);% Plot ARIMA(0,0,0) forecast vs actual test data
plot(train_size+1:n, test_data, 'k', 'LineWidth', 1.5); hold on;
plot(train_size+1:n, forecast_000, 'r', 'LineWidth', 1.5);
title('ARIMA(0,0,0) Model vs Actual Test Data');
ylabel('time interval (s)');
xlim([train_size n]);
legend('Actual', 'Forecast', 'Location', 'eastoutside');

%% ARIMA(1,0,0) Model
model_100 = arima(1, 0, 0);
fit_100 = estimate(model_100, train_data');
% Generate forecast from ARIMA(1,0,0) model
[forecast_100, ~] = forecast(fit_100, test_size, 'Y0', train_data');
subplot(4,1,3); % Plot ARIMA(1,0,0) forecast vs actual test data
plot(train_size+1:n, test_data, 'k', 'LineWidth', 1.5); hold on;
plot(train_size+1:n, forecast_100, 'b', 'LineWidth', 1.5);
title('ARIMA(1,0,0) Model vs Actual Test Data');
ylabel('time interval (s)');
xlim([train_size n]);
legend('Actual', 'Forecast', 'Location', 'eastoutside');

%% SARIMA Model
model_sarima = arima('D', 1, 'Seasonality', 4);
fit_sarima = estimate(model_sarima, train_data');
[forecast_sarima, ~] = forecast(fit_sarima, test_size, 'Y0', train_data');
subplot(4,1,4); % Plot SARIMA forecast vs actual test data
plot(train_size+1:n, test_data, 'k', 'LineWidth', 1.5); hold on;
plot(train_size+1:n, forecast_sarima, 'g', 'LineWidth', 1.5);
title('SARIMA Model vs Actual Test Data');
xlabel('interval number');
ylabel('time interval (s)');
xlim([train_size n]);
legend('Actual', 'Forecast', 'Location', 'eastoutside');

% RMSE for each model
rmse_000 = sqrt(mean((test_data - forecast_000').^2));
rmse_100 = sqrt(mean((test_data - forecast_100').^2));
rmse_sarima = sqrt(mean((test_data - forecast_sarima').^2));
fprintf('Closed loop:\n');
fprintf('RMSE for ARIMA(0,0,0): %.2f\n', rmse_000);
fprintf('RMSE for ARIMA(1,0,0): %.2f\n', rmse_100);
fprintf('RMSE for SARIMA: %.2f\n', rmse_sarima);

%% Open loop forecasts -> one step ahead
data_for_forecasts = [train_data(length(train_data)), test_data];
% the SARIMA model needs more than one previous time step
% with seasonality 4 the model needs the last 4+1 values
data_for_forecasts2 = [train_data((length(train_data)-4):length(train_data)), test_data];
for i = 1:test_size
    forecast_000(i) = forecast(fit_000, 1, data_for_forecasts(i));
    forecast_100(i) = forecast(fit_100, 1, data_for_forecasts(i));
    forecast_sarima(i) = forecast(fit_sarima, 1, data_for_forecasts2(i:(i+4))');  % [CHANGED p.15] i+24 -> i+4
end

%% plot
figure('Position', [100 100 750 800]);
sgtitle([names{video} ': open loop forecasts']);
% Plot ARIMA(0,0,0) forecast vs actual test data
subplot(3,1,1);
plot(train_size+1:n, test_data, 'k', 'LineWidth', 1.5); hold on;
plot(train_size+1:n, forecast_000, 'r', 'LineWidth', 1.5);
title('ARIMA(0,0,0) Model vs Actual Test Data');
ylabel('time interval (s)');
xlim([train_size n]);
legend('Actual', 'Forecast', 'Location', 'eastoutside');
% Plot ARIMA(1,0,0) forecast vs actual test data
subplot(3,1,2);
plot(train_size+1:n, test_data, 'k', 'LineWidth', 1.5); hold on;
plot(train_size+1:n, forecast_100, 'b', 'LineWidth', 1.5);
title('ARIMA(1,0,0) Model vs Actual Test Data');
ylabel('time interval (s)');
xlim([train_size n]);
legend('Actual', 'Forecast', 'Location', 'eastoutside');
% Plot SARIMA forecast vs actual test data
subplot(3,1,3);
plot(train_size+1:n, test_data, 'k', 'LineWidth', 1.5); hold on;
plot(train_size+1:n, forecast_sarima, 'g', 'LineWidth', 1.5);
title('SARIMA Model vs Actual Test Data');
xlabel('interval number');
ylabel('time interval (s)');
xlim([train_size n]);
legend('Actual', 'Forecast', 'Location', 'eastoutside');

% RMSE for each model
rmse_000 = sqrt(mean((test_data - forecast_000').^2));
rmse_100 = sqrt(mean((test_data - forecast_100').^2));
rmse_sarima = sqrt(mean((test_data - forecast_sarima').^2));

% RMSE values
fprintf('Open loop:\n');
fprintf('RMSE for ARIMA(0,0,0): %.2f\n', rmse_000);
fprintf('RMSE for ARIMA(1,0,0): %.2f\n', rmse_100);
fprintf('RMSE for SARIMA: %.2f\n', rmse_sarima);

end

%flow = the inverse of the  time intervals: flow = 1 / interval (people per second).
colours = {[0.85 0.1 0.1], [0.1 0.2 0.85]};   % red for families, blue for individuals
window_size = 10;   % moving average over 10 people, as in the trend component

figure('Position', [100 100 750 450]);
hold on;
for video = 1:2
    t = round(readmatrix(files{video}, 'Range', ranges{video}), 1);
    intervals = diff(t);           % time interval between consecutive entries (s)
    start_times = t(1:end-1);      % each interval starts at the earlier person's entry time

    % flow trend = people in a window of 10 / time they took
    %            = 1 / (moving average of the intervals).
    % (Averaging 1/interval directly would overstate the flow, because very
    % short intervals give very large values.)
    plot(start_times, 1 ./ movmean(intervals, window_size), 'Color', colours{video}, 'LineWidth', 2);
    fprintf('%s: overall flow = 1/mean interval = %.2f people/s\n', names{video}, 1/mean(intervals));
end

title('Flow rate trend (over a moving window of 10 people)');
xlabel('time in video (s)');
ylabel('flow (people/s)');
legend(names, 'Location', 'eastoutside');
grid on;
