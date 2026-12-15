"""Fit an in-plane coordinate MLP to the local matcher’s selected 3B pose."""
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
import region_match as rm
from network import DisplacementField3D
from estimate_initial_pose import Pose, sample_volume_at_pose

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
SAMPLE = 'xenium_0040243_3B'
RUN = SAMPLE + '_local_nn_pose4'
SEED = 42


def neural_map(A, X, Y, shape, pose):
    """Use the components of the neural field tangent to the selected CT plane."""
    torch.manual_seed(SEED)
    net = DisplacementField3D([64,64,64], zero_init_output=True)
    basis = torch.tensor(pose.rotation.as_matrix()[:, :2].copy(), dtype=torch.float32)
    size = torch.tensor(shape, dtype=torch.float32) - 1
    points = torch.tensor(X, dtype=torch.float32) * 2 / size - 1
    shifts = torch.tensor(Y-rm.apply_affine(A,X), dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(torch.linspace(-1,1,37),torch.linspace(-1,1,21), indexing='ij'),-1)
    optimizer = torch.optim.Adam(net.parameters(),lr=.003)
    for _ in range(400):
        delta = net(points) @ basis
        field = net(grid) @ basis
        smooth = sum(field.diff(dim=i).square().mean() for i in (0,1))
        loss = torch.nn.functional.smooth_l1_loss(delta, shifts) + .1*smooth + .01*field.square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def warp(q):
        xy = torch.as_tensor(q,dtype=torch.float32)*2/size-1
        residual = torch.cat([net(chunk) @ basis for chunk in xy.split(16384)])
        return rm.apply_affine(A,q) + residual.numpy()
    return warp


def main():
    torch.set_num_threads(2)
    ref = np.load(DATA / f'{SAMPLE}_ref.npy')
    vol = np.load(DATA / f'{SAMPLE}_volume.npy', mmap_mode='r')
    with np.load(DATA / f'{SAMPLE}_ref_initial_pose.npz') as z:
        pose = Pose.from_6dof(z['candidate_poses'][3])
    params = rm.MatchParams()
    ct = sample_volume_at_pose(vol, pose, ref.shape)
    result = rm.align_candidate(ct, rm.xenium_features(ref,params),params)
    X,Y = result.X,result.Y
    print(len(X),'inliers')
    # Validation measures interpolation within a fixed, already screened match set.
    errors = np.empty((len(X),3))
    for test in np.array_split(np.random.default_rng(SEED).permutation(len(X)),5):
        train = np.setdiff1d(np.arange(len(X)),test)
        x,y = X[train],Y[train]
        A = np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0].T
        tps = rm.tps_map(A,x,y,params.tps_smoothing)
        nn = neural_map(A,x,y,ref.shape,pose)
        for j, pred in enumerate([rm.apply_affine(A,X[test]),tps(X[test]),nn(X[test])]):
            errors[test,j] = np.linalg.norm(pred-Y[test],axis=1)
    print('Held-out mean',errors.mean(0),'median',np.median(errors,0))
    A = result.A_aff
    nn = neural_map(A,X,Y,ref.shape,pose)
    tps = rm.tps_map(A,X,Y,params.tps_smoothing)
    affine = rm.lift_to_3d(pose,lambda q: rm.apply_affine(A,q),ref.shape)
    coords = rm.lift_to_3d(pose,nn,ref.shape)
    normal = pose.rotation.as_matrix()[:,2]
    np.testing.assert_allclose((coords-affine)@normal,0,atol=1e-6)
    area = np.cross(np.diff(coords,axis=0)[:,:-1],np.diff(coords,axis=1)[:-1])@normal
    print('min oriented area',area.min(),'folds',(area<=0).sum())
    shifts = [np.linalg.norm(g-affine,axis=-1) for g in (rm.lift_to_3d(pose,tps,ref.shape),coords)]
    print('RMS from affine',np.sqrt(np.mean(np.square(shifts),axis=(1,2))))
    np.save(DATA / f'{RUN}_coords.npy',coords.astype('f'))
    np.savez(DATA / f'{RUN}_matches.npz',X=X,Y=Y,affine=A,heldout_errors=errors,methods=['Affine','TPS','Neural'])
    fig,axs=plt.subplots(1,5,figsize=(16,6),layout='constrained')
    for ax,img,title in zip(axs,[ref,rm.sample_volume(vol,coords)],['Xenium','Neural CT slice']):
        ax.imshow(rm.norm01(img),cmap='gray')
        ax.set_title(title)
    for ax,img,name in zip(axs[2:],shifts,['TPS','Neural']):
        im=ax.imshow(img,cmap='viridis',vmin=0,vmax=np.max(shifts))
        ax.scatter(X[:,1],X[:,0],s=4,color='white',alpha=.8)
        ax.set_title(name+' shift from affine')
    for ax in axs[:4]:
        ax.axis('off')
    fig.colorbar(im,ax=axs[2:4],orientation='horizontal',shrink=.72,label='Displacement (pixels) · white dots show matches')
    ax=axs[-1]
    ax.bar(['Affine','TPS','Neural'],errors.mean(0),color=['#8599af','#cf854b','#168878'])
    ax.set_title('Held-out mean error (px)')
    ax.set_ylim(0,errors.mean(0).max()*1.2)
    ax.bar_label(ax.containers[0],fmt='%.2f',padding=4)
    fig.suptitle(f'3B · pose 4    |    {len(X)} local matches    |    Five-fold interpolation check',fontsize=17)
    fig.savefig(BASE / 'figure' / f'{RUN}.png',dpi=180)


if __name__=='__main__':
    main()
