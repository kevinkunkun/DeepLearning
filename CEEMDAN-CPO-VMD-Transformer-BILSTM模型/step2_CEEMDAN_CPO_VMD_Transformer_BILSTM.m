clc;
clear
close all
X = xlsread('风电场预测.xlsx');
X = X(5665:8640,:);  %选取3月份数据，最后一列要是预测值哦
load Co_data.mat
IMF = Co_data';
disp('…………………………………………………………………………………………………………………………')
disp('CEEMDAN-CPO-VMD-Transformer-BILSTM预测')
disp('…………………………………………………………………………………………………………………………')

%% 对每个分量建模
for uu=1:size(IMF,2)
    X_imf=[X(:,1:end-1),IMF(:,uu)];


    n_in = 5;  % 输入前5个时刻的数据
    n_out = 1 ; % 此程序为单步预测，因此请将n_out设置为1
    or_dim = size(X,2) ;       % 记录特征数据维度
    num_samples = length(X_imf)- n_in; % 样本个数
    scroll_window = 1;  %如果等于1，下一个数据从第二行开始取。如果等于2，下一个数据从第三行开始取
    [res] = data_collation(X_imf, n_in, n_out, or_dim, scroll_window, num_samples);


    % 训练集和测试集划分

    num_size = 0.8;                              % 训练集占数据集比例
    num_train_s = round(num_size * num_samples); % 训练集样本个数  

    %% 归一化前的数据处理
    P_train = res(1: num_train_s,1);
    P_train = reshape(cell2mat(P_train)',n_in*or_dim,num_train_s);
    T_train = res(1: num_train_s,2);
    T_train = cell2mat(T_train)';

    P_test = res(num_train_s+1: end,1);
    P_test = reshape(cell2mat(P_test)',n_in*or_dim,num_samples-num_train_s);
    T_test = res(num_train_s+1: end,2);
    T_test = cell2mat(T_test)';


    %  数据归一化
    [p_train, ps_input] = mapminmax(P_train, 0, 1);
    p_test = mapminmax('apply', P_test, ps_input);

    [t_train, ps_output] = mapminmax(T_train, 0, 1);
    t_test = mapminmax('apply', T_test, ps_output);

    vp_train = reshape(p_train,n_in,or_dim,num_train_s);
    vp_test = reshape(p_test,n_in,or_dim,num_samples-num_train_s);

    vt_train = t_train;
    vt_test = t_test;

    f_ = [size(vp_train,1) size(vp_train,2)];
    outdim = n_out;

    %%  数据平铺 

    for i = 1:size(P_train,2)
        trainD{i,:} = (reshape(p_train(:,i),size(p_train,1),1,1));
    end

    for i = 1:size(p_test,2)
        testD{i,:} = (reshape(p_test(:,i),size(p_test,1),1,1));
    end

    numFeatures = size(p_train,1);
    numKeyChannels = 4*32;
%% 构建transformer网络
layers = [ 
    sequenceInputLayer(numFeatures,Name="input")
    positionEmbeddingLayer(numFeatures,256,Name="pos-emb");
    additionLayer(2, Name="add")
    selfAttentionLayer(4,numKeyChannels ,'AttentionMask','causal')
    selfAttentionLayer(4,numKeyChannels )
    indexing1dLayer("last")
    bilstmLayer(50)
    fullyConnectedLayer(1)
    regressionLayer];

lgraph0 = layerGraph(layers);
lgraph0 = connectLayers(lgraph0,"input","add/in2");

    %% Set the hyper parameters for unet training
    options0 = trainingOptions('adam', ...                 % 优化算法Adam
        'MaxEpochs', 100, ...                            % 最大训练次数
        'GradientThreshold', 1, ...                       % 梯度阈值
        'InitialLearnRate', 0.001, ...         % 初始学习率
        'LearnRateSchedule', 'piecewise', ...             % 学习率调整
        'LearnRateDropPeriod',20, ...                   % 训练100次后开始调整学习率
        'LearnRateDropFactor',0.005, ...                    % 学习率调整因子
        'L2Regularization', 0.00001, ...         % 正则化参数
        'ExecutionEnvironment', 'gpu',...                 % 训练环境
        'Verbose', 1, ...                                 % 关闭优化过程
        'Plots', 'training-progress');                    % 画出曲线
    % % start training
    %  训练
    net = trainNetwork(trainD,vt_train',lgraph0,options0);
    %analyzeNetwork(net);% 查看网络结构
    %  预测
    t_sim1 = predict(net, trainD);
    t_sim2 = predict(net, testD);

    %  数据反归一化
    T_sim1 = mapminmax('reverse', t_sim1, ps_output);
    T_sim2 = mapminmax('reverse', t_sim2, ps_output);

    %  数据格式转换
    imf_T_sim1(:,uu) = double(T_sim1);% cell2mat将cell元胞数组转换为普通数组
    imf_T_sim2(:,uu) = double(T_sim2);
end

%% 重构出到真实的测试集与训练集
[res] = data_collation(X, n_in, n_out, or_dim, scroll_window, num_samples);
% 训练集和测试集划分
%% 归一化前的数据处理
T_train = res(1: num_train_s,2);
T_train = cell2mat(T_train)';

T_test = res(num_train_s+1: end,2);
T_test = cell2mat(T_test)';

%% 各分量预测的结果相加
T_sim_a = sum(imf_T_sim1,2);
T_sim_b = sum(imf_T_sim2,2);


% 指标计算
disp('…………训练集误差指标…………')
[mae1,rmse1,mape1,error1]=calc_error(T_train,T_sim_a');
fprintf('\n')

figure('Position',[200,300,600,200])
plot(T_train);
hold on
plot(T_sim_a')
legend('真实值','预测值')
title('CEEMDAN-CPO-VMD-Transformer-BILSTM训练集预测效果对比')
xlabel('样本点')
ylabel('发电功率')

disp('…………测试集误差指标…………')
[mae2,rmse2,mape2,error2]=calc_error(T_test,T_sim_b');
fprintf('\n')


figure('Position',[200,300,600,200])
plot(T_test);
hold on
plot(T_sim_b')
legend('真实值','预测值')
title('CEEMDAN-CPO-VMD-Transformer-BILSTM预测集预测效果对比')
xlabel('样本点')
ylabel('发电功率')

figure('Position',[200,300,600,200])
plot(T_sim_b'-T_test)
title('CEEMDAN-CPO-VMD-Transformer-BILSTM误差曲线图')
xlabel('样本点')
ylabel('发电功率')