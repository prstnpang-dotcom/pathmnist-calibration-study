from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent
# Re-render frozen summary values only; no model fitting or inferential changes.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9})
palette=['#155F69','#A64A35','#7964A0','#B8821E','#286EAA','#697B37']
names={'local_split_cp':'Local CP','source_plus_correction':'B: common','matched_correction':'Matched common','unpenalized':'Unpenalized','penalized':'C: group-adjusted','target_only':'Target-only'}
rep=pd.read_csv(OUT/'figure_data/replication.csv')
fig,axs=plt.subplots(2,3,figsize=(7.7,4.5),sharey=True)
methods=['cp','fedcp','gcfcp_delta_25','gcfcp_delta_250','gcfcp_delta_2500']
for ax,g in zip(axs.flat,['Marginal','G1','G2','G3','G4','G5']):
    d=rep[(rep.group==g)&(rep.metric=='coverage')].set_index('method').loc[methods]
    x=np.arange(5)
    ax.errorbar(x-.07,100*d.paper_mean,yerr=100*d.paper_se,fmt='o',mfc='white',mec=palette[1],color=palette[1],capsize=2,label='Published',ms=4)
    ax.errorbar(x+.07,100*d.run_mean,yerr=100*d.run_se,fmt='o',color=palette[0],capsize=2,label='Rerun',ms=4)
    ax.axhline(90,ls='--',color='0.55',lw=.8);ax.set_title('Overall' if g=='Marginal' else g)
    ax.set_xticks(x,['CP','FedCP','GC\n25','GC\n250','GC\n2500']);ax.set_ylim(84,95)
for ax in axs[:,0]:ax.set_ylabel('Coverage (%)')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
fig.tight_layout(rect=(0,.07,1,1));fig.savefig(OUT/'figures/replication.pdf');plt.close(fig)

budget=pd.read_csv(OUT/'figure_data/budget.csv');budget=budget[budget.group=='Overall']
fig,axs=plt.subplots(2,2,figsize=(7.7,5.0))
for (m,name),col in zip(names.items(),palette):
    d=budget[budget.method==m].sort_values('budget')
    for ax,field,factor in zip(axs.flat,['coverage','mean_repeated_gap','set_size'],[100,100,1]):ax.plot(d.budget,d[field]*factor,'o-',color=col,label=name,ms=4,lw=1.2)
for ax,title in zip(axs.flat,['Overall coverage (%)','Mean worst-group shortfall (pp)','Mean set size (classes)']):
    ax.set_title(title);ax.set_xticks([32,64,128,256]);ax.set_xlabel('Target labels');ax.grid(alpha=.18)
axs[0,0].axhline(90,color='0.5',ls='--',lw=.8)
axs[1,1].axis('off');axs[1,1].legend(*axs[0,0].get_legend_handles_labels(),loc='center',frameon=False,fontsize=11)
fig.tight_layout();fig.savefig(OUT/'figures/budget.pdf');plt.close(fig)

sim=pd.read_csv(OUT/'figure_data/simulation.csv')
fig,axs=plt.subplots(4,2,figsize=(7.7,8.3),sharex=True,sharey=True)
ymin=min(0,100*(sim.gap_improvement-1.96*sim.mcse).min());ymax=max(0,100*(sim.gap_improvement+1.96*sim.mcse).max())
for row,b in enumerate([32,64,128,256]):
 for col,comp in enumerate(['balanced','imbalanced']):
    ax=axs[row,col];d=sim[(sim.composition==comp)&(sim.budget==b)];common=d[d.mechanism=='common']
    for j,(mech,label) in enumerate([('rare_positive','Atom 4: positive shift'),('rare_negative','Atom 4: negative shift'),('multi','Mixed atom shifts')]):
        z=pd.concat([common,d[d.mechanism==mech].sort_values('eta')]);x=z.eta.to_numpy().copy();x[1:]+=(-.0012,0,.0012)[j]
        ax.errorbar(x,100*z.gap_improvement,yerr=196*z.mcse,color=palette[j],marker=['o','s','^'][j],ls=['-','--',':'][j],capsize=2,ms=3.5,lw=1.1,label=label)
    ax.axhline(0,color='0.65',ls='--',lw=.8);ax.set_title(('Balanced' if col==0 else '5% in atom 4')+f' | {b} labels')
    ax.set_ylim(ymin-1,ymax+1);ax.set_xticks([0,.04,.08,.12]);ax.grid(alpha=.15)
    if col==0:ax.set_ylabel('B minus C gap (pp)')
for ax in axs[-1]:ax.set_xlabel('Shift magnitude')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,fontsize=9,frameon=False)
fig.tight_layout(rect=(0,.045,1,1));fig.savefig(OUT/'figures/simulation.pdf');plt.close(fig)


review=pd.read_csv(OUT/'figure_data/review.csv');risk_summary=pd.read_csv(OUT/'figure_data/risk_summary.csv').set_index('method')
selected=['local_split_cp','source_plus_correction','penalized'];x=np.arange(3)
fig,axs=plt.subplots(1,2,figsize=(7.7,3.3))
for j,(policy,label,col) in enumerate([('singleton','Set rule',palette[0]),('confidence','Confidence',palette[1])]):
    z=review[review.policy==policy].set_index('method').loc[selected]
    axs[0].bar(x+(j-.5)*.32,z.missed_per1000,width=.32,label=label,color=col)
axs[0].set_ylabel('Errors outside review / 1,000');axs[0].set_title('Equal review volume');axs[0].legend(frameon=False,fontsize=9)
z=risk_summary.loc[selected];axs[1].bar(x,100*z.probability,color=palette[0]);axs[1].errorbar(x,100*z.probability,yerr=np.array([100*(z.probability-z.MC_lower),100*(z.MC_upper-z.probability)]),fmt='none',color='black',capsize=3)
axs[1].set_ylabel('Draws with a group below 88% (%)');axs[1].set_title('500 target-label draws');axs[1].set_ylim(0,65)
for ax in axs:ax.set_xticks(x,['Local CP','B: common','C: group-\nadjusted']);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.tight_layout();fig.savefig(OUT/'figures/review.pdf');plt.close(fig)
lb=pd.read_csv(OUT/'figure_data/local_budget.csv');lb=lb[lb.group=='Overall']
fig,axs=plt.subplots(1,2,figsize=(7.7,2.9))
for m,col in zip(['local_split_cp','source_plus_correction'],palette):
    z=lb[lb.method==m].sort_values('budget')
    for ax,field,factor in zip(axs,['coverage','set_size'],[100,1]):ax.plot(z.budget,z[field]*factor,'o-',color=col,label=names[m],ms=4)
for ax,field,factor in zip(axs,['coverage','set_size'],[100,1]):
    ax.axhline(float(lb[lb.method=='source_direct'][field].iloc[0])*factor,color='0.45',ls='--',label='Source only')
    ax.set_xticks([32,64,128,256]);ax.set_xlabel('Target labels');ax.grid(alpha=.15)
axs[0].axhline(90,color='0.65',ls=':',lw=1);axs[0].set_ylabel('Coverage (%)');axs[1].set_ylabel('Mean set size (classes)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=9);fig.tight_layout(rect=(0,.16,1,1));fig.savefig(OUT/'figures/local_budget.pdf');plt.close(fig)

transport = pd.read_csv(OUT/'figure_data/transport.csv')
fig,axs=plt.subplots(1,2,figsize=(7.7,3.2),sharey=True)
for ax,cohort in zip(axs,['source','external']):
    for j,(method,label) in enumerate([('FedCP','FedCP'),('GC-FCP-250','GC-FCP 250')]):
        z=transport[(transport.cohort==cohort)&(transport.method==method)].set_index('group').loc[['Overall','G1','G2','G3','G4','G5']]
        ax.errorbar(np.arange(6)+(j-.5)*.12,100*z.coverage,yerr=np.array([100*(z.coverage-z.coverage_lower),100*(z.coverage_upper-z.coverage)]),fmt='o',color=palette[j],capsize=2,ms=4,label=label)
    ax.axhline(90,color='0.5',ls='--',lw=.8);ax.set_title('Source holdout' if cohort=='source' else 'External cohort');ax.set_xticks(np.arange(6),['All','G1','G2','G3','G4','G5']);ax.set_xlabel('Prediction group');ax.set_ylim(58,98);ax.grid(axis='y',alpha=.15)
axs[0].set_ylabel('Coverage (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False);fig.tight_layout(rect=(0,.12,1,1));fig.savefig(OUT/'figures/transport.pdf');plt.close(fig)
