$$\tilde{x}_{j}=\frac{x_{j}-\mu_{j}^{\mathrm{tr}}}{s_{j}^{\mathrm{tr}}},\qquad j=1,\dots,d$$

$$H_{1}=\phi\!\left(XW_{1}+b_{1}\right),\qquad W_{1}\sim\mathcal{U}[-1,1]$$

$$z(x)=[\,x,\ \psi(x)\,],\quad \Omega=XX^{\top},\quad \hat{\Omega}=\psi(X)\psi(X)^{\top}=\mathcal{K}(X,X)$$

$$\min_{\beta}\ \frac{\eta}{2}\lVert\beta\rVert_{F}^{2}+\frac{1}{2\lambda}\sum_{i=1}^{N}\zeta_{i}^{\top}\zeta_{i}\quad\text{s.t.}\quad y_{i}-\beta^{\top}z(x_{i})=\zeta_{i}$$

$$\frac{1}{2\lambda}\zeta^{\top}\zeta\ \ge\ \zeta^{\top}h-\frac{\lambda}{2}h^{\top}h$$

$$\hat{f}(\beta,H)=\sum_{i=1}^{N}\Big[\big(y_{i}-\beta^{\top}z(x_{i})\big)^{\top}h_{i}-\frac{\lambda}{2}h_{i}^{\top}h_{i}\Big]+\frac{\eta}{2}\operatorname{Tr}(\beta^{\top}\beta)$$

$$y_{i}=\beta^{\top}z(x_{i})+\lambda h_{i},\qquad \beta=\frac{1}{\eta}\sum_{i=1}^{N}z(x_{i})\,h_{i}^{\top}$$

$$H=\Big(\frac{1}{\eta}\big(\Omega+\hat{\Omega}\big)+\lambda I\Big)^{-1}Y$$

$$\hat{y}(x)=\arg\max_{c}\ \frac{1}{\eta}\sum_{j=1}^{N}h_{jc}\Big[\mathcal{K}(x_{j},x)+x_{j}^{\top}x\Big]$$

$$K_{ij}=\exp\!\Big(-\frac{\lVert x_{i}-x_{j}\rVert^{2}}{2\sigma}\Big)+x_{i}^{\top}x_{j}$$

$$\beta=\Big(\frac{1}{C}K+c_{1}I\Big)^{-1}Y$$

$$f(x)=\frac{1}{C}\,k(x,X)\,\beta=k(x,X)\,(K+\lambda I)^{-1}Y,\qquad \lambda=C\,c_{1}$$

$$\hat{y}(x)=\arg\max_{c}f_{c}(x),\qquad s(x)=f_{1}(x)-f_{0}(x)$$

$$\tilde{x}\leftarrow\frac{\tilde{x}}{\sqrt{d}}\quad\Longrightarrow\quad (XX^{\top})_{ii}=1$$

$$T_{\mathrm{build}}=O(N^{2}d),\quad T_{\mathrm{solve}}=O(N^{3}),\quad M=8N^{2}\ \text{bytes},\quad T_{\mathrm{test}}=O(Nd)$$

$$\begin{aligned}\min_{w,b,\xi}\ &\tfrac12\lVert w\rVert^{2}+C\sum_{i}\xi_{i}\\ \text{s.t.}\ &y_{i}(w^{\top}\varphi(x_{i})+b)\ge1-\xi_{i},\ \xi_{i}\ge0\end{aligned}$$

$$\hat{w}=\arg\min_{w}\ \lVert Y-Xw\rVert_{2}^{2}+\alpha\lVert w\rVert_{2}^{2}=(X^{\top}X+\alpha I)^{-1}X^{\top}Y$$

$$\min_{w}\ \frac12\lVert w\rVert^{2}+C\sum_{i}\log\!\big(1+e^{-y_{i}w^{\top}x_{i}}\big)$$

$$\hat{y}(x)=\arg\max_{c}\sum_{i\in\mathcal{N}_{k}(x)}w_{i}\,\mathbb{1}[y_{i}=c]$$

$$D=[\,X,\ g(XW+b)\,],\qquad \beta=(D^{\top}D+\lambda I)^{-1}D^{\top}Y$$

$$\hat{y}(x)=\operatorname{mode}\{T_{b}(x)\}_{b=1}^{B}$$

$$\begin{aligned}p_{t}&=\operatorname{softmax}\!\Big(\frac{z_{t}}{T}\Big),\quad p_{s}=\operatorname{softmax}\!\Big(\frac{z_{s}}{T}\Big),\\ q_{s}&=\operatorname{softmax}(z_{s}),\quad T=2\end{aligned}$$

$$\begin{aligned}L_{\mathrm{total}}&=\alpha\,\mathrm{KL}\big(p_{t}\,\Vert\,p_{s}\big)+(1-\alpha)\,L_{\mathrm{CBF}}(y,q_{s}),\\ \alpha&=0.5\end{aligned}$$

$$L_{\mathrm{CBF}}(y,q)=-\frac{1-\beta}{1-\beta^{\,n_{y}}}\,(1-q_{y})^{\gamma}\log q_{y}$$

$$H^{c}=\operatorname{ReLU}\Big(\sum_{k}w_{k}^{c}A^{k}\Big)$$

$$\begin{aligned}\mathrm{Acc}&=\tfrac{TP+TN}{TP+TN+FP+FN},\quad \mathrm{Sens}=\tfrac{TP}{TP+FN},\quad \mathrm{Spec}=\tfrac{TN}{TN+FP},\\ \mathrm{Prec}&=\tfrac{TP}{TP+FP},\quad F_{1}=\tfrac{2\,\mathrm{Prec}\,\mathrm{Sens}}{\mathrm{Prec}+\mathrm{Sens}}\end{aligned}$$

$$\begin{aligned}\mathrm{BA}&=\tfrac12(\mathrm{Sens}+\mathrm{Spec}),\\ \mathrm{MCC}&=\frac{TP\cdot TN-FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}\end{aligned}$$

$$\mathrm{AUC}=\frac{1}{n_{+}n_{-}}\sum_{i:\,y_{i}=1}\ \sum_{j:\,y_{j}=0}\Big[\mathbb{1}(s_{i}>s_{j})+\tfrac12\mathbb{1}(s_{i}=s_{j})\Big]$$

$$\Delta=\frac{1}{M}\sum_{t=1}^{M}\big(u_{t}^{\mathrm{R}}-u_{t}^{m}\big),\qquad \mathrm{CI}_{95}=\big[\Delta^{*}_{(0.025)},\,\Delta^{*}_{(0.975)}\big]$$

$$\chi^{2}_{F}=\frac{12\,n}{k(k+1)}\Big[\sum_{j=1}^{k}\bar{R}_{j}^{\,2}-\frac{k(k+1)^{2}}{4}\Big],\qquad \mathrm{CD}=q_{\alpha}\sqrt{\frac{k(k+1)}{6n}}$$

$$p^{\mathrm{H}}_{(i)}=\min\Big\{1,\ \max_{j\le i}\,(m-j+1)\,p_{(j)}\Big\}$$
