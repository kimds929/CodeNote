

class MeanRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.X = None
        self.A = None
        self.lambda_ = 1e-10
        self.alpha = None
        self.noise_std = None
        self.feature_dim = hidden_dim//2

        self.alpha_param = nn.Parameter(torch.randn(1))
        # self.noise_std_param = nn.Parameter(torch.zeros(1))
        

        self.block = nn.Sequential(
            # EmbeddingBlock(input_dim, flatten=True),
            # nn.ReLU(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.feature_dim),
            nn.ReLU()
        )
        self.header = nn.Linear(self.feature_dim, 1)

        self.reset_covariance()

    def reset_covariance(self):
        self.A = torch.zeros(self.feature_dim, self.feature_dim) + self.lambda_*torch.eye(self.feature_dim)  

    def set_covariance(self, x):
        with torch.no_grad():
            X = self.feature_extractor(x)
            self.A += (X.T @ X)

    def forward_alpha(self, x):
        if self.training:
            for name, param in self.named_parameters():
                if name.split('.')[0] in ['block']:
                    param.requires_grad = False
                elif name.split('.')[0] in ['header', 'alpha_param', 'noise_std_param']:
                    param.requires_grad = True

        with torch.no_grad():
            context = self.feature_extractor(x)
            mu = self.header(context)

        A_inv = torch.linalg.pinv(self.A)
        var = torch.einsum("nd,de,ne->n", context, A_inv, context).reshape(-1, 1)

        self.alpha = torch.nn.functional.softplus(self.alpha_param) + 1e-10
        # self.noise_std = torch.nn.functional.softplus(self.noise_std_param) + 1e-10
        
        # total_var = self.alpha.pow(2)* var + self.noise_std.pow(2)
        total_var = self.alpha.pow(2)* (var +1)
        total_std = torch.sqrt(total_var.clamp_min(1e-10))

        return mu, total_std

    def feature_extractor(self, x):
        return self.block(x)

    def forward(self, x):
        if self.training:
            for name, param in self.named_parameters():
                if name.split('.')[0] in ['block', 'header']:
                    param.requires_grad = True
                elif name.split('.')[0] in ['alpha_param', 'noise_std_param']:
                    param.requires_grad = False

        self.X = self.feature_extractor(x)
        mu = self.header(self.X)
        return mu

    def predict(self, x):
        return self.forward_alpha(x)


model = MeanRegressor(input_dim=1)
sum(p.numel() for p in model.parameters() if p.requires_grad)
# model(torch.rand(10,1).to(device))


# Mu 학습
def mse_loss(model, batch, **kwargs):
    batch_X, batch_y = batch
    pred = model(batch_X)
    return nn.functional.mse_loss(pred, batch_y)

tm0 = TorchModeling(model, device=device)
tm0.compile(optimizer= optim.Adam(model.parameters(), lr=1e-3)
            ,loss_function = mse_loss
            , early_stop_loss = EarlyStopping(patience=100)
            )
tm0.train_model(train_loader=train_loader, epochs=300)


# 모델 추론 및 시각화
X_linspace = torch.linspace(-6, 6, steps=100, device=device).unsqueeze(1)
with torch.no_grad():
    mu_pred_lin = model(X_linspace.to(device))

X_linspace = X_linspace.to('cpu')

plt.figure(figsize=(10, 6))
plt.scatter(X_train, y_train, color='steelblue')
plt.plot(X_linspace, mu_pred_lin.to('cpu'))
plt.plot(X_linspace, f.true_f(X_linspace))
plt.ylim(-2.5, 4.5)
plt.show()


# Covariance Matrix Setting
# model.reset_covariance()
model.set_covariance(X_train)

# plt.plot(model.forward_alpha(X_linspace.to(device))[1].detach())
# plt.plot(1/model.forward_alpha(X_linspace.to(device))[1].detach())

# Std 학습
def gaussian_loss(model, batch, **kwargs):
    batch_X, batch_y = batch
    pred_mu, pred_std = model.forward_alpha(batch_X)
    pred_var = pred_std.pow(2)
    return nn.functional.gaussian_nll_loss(input=pred_mu, target=batch_y, var=pred_var,
                                           full=True, reduction="mean")


tm1 = TorchModeling(model, device=device)
tm1.compile(optimizer= optim.Adam(model.parameters(), lr=1e-3)
            ,loss_function = gaussian_loss
            , early_stop_loss = EarlyStopping(patience=100)
            )
tm1.train_model(train_loader=train_loader, epochs=300)

# model.alpha


# 모델 추론 및 시각화
# X_linspace = torch.linspace(-6, 6, steps=100, device=device).unsqueeze(1)
with torch.no_grad():
    mu_pred_lin, std_pred_lin = model.predict(X_linspace.to(device))
lower_cpu = (mu_pred_lin - 1*std_pred_lin).to('cpu').numpy().ravel()
upper_cpu = (mu_pred_lin + 1*std_pred_lin).to('cpu').numpy().ravel()

X_linspace = X_linspace.to('cpu')

plt.figure(figsize=(10, 6))
plt.scatter(X_train, y_train, color='steelblue')
plt.plot(X_linspace, mu_pred_lin.to('cpu'))
plt.plot(X_linspace, f.true_f(X_linspace))
plt.fill_between(X_linspace.numpy().ravel(), lower_cpu, upper_cpu, alpha=0.2)
plt.ylim(-2.5, 4.5)
plt.show()