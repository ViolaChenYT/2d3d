"""Dense MIND comparison of the outer shape-context rings on a fixed pose or a learned surface."""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from MIND import mind_descriptor_2d_multichannel
from semantic_align import Params, ct_edges, xenium_response, suppress_ridges, threshold_ridges


def edge_params():
    return Params(ct_canny_quant=(.79,.80), ct_canny_sigma=3, min_edge_len=30,
                  xen_density_sigma=1.5, xen_clahe_clip=.01, xen_clahe_tile=64,
                  xen_ridge_sigmas=(2,3,4), xen_nms_sigma=1.5, xen_hysteresis_pct=(79,80))


def reference_mask(ref, params):
    if ref.ndim == 3:
        ref = ref.mean(axis=0)
    if ref.ndim != 2 or not np.any(ref != params.xen_pad_value):
        raise ValueError("Expected a nonempty Xenium image")
    source = xenium_response(ref, params)
    source['peaks'] = suppress_ridges(source['ridge'], params.xen_nms_sigma)
    return threshold_ridges(source, params.xen_hysteresis_pct, None)['edges']


def lattice(shape, stride):
    axes = [np.linspace(0,n-1,int(np.ceil((n-1)/stride))+1) for n in shape]
    return np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1)


def describe(mask, grid, device):
    if not mask.any():
        raise ValueError('Cannot compute edge MIND on an empty mask')
    from edge_landmarks import shape_context
    context = shape_context(grid.reshape(-1,2),mask)[:,24:]
    tensor = torch.as_tensor(context.reshape(*grid.shape[:2],36),device=device,dtype=torch.float32)
    return mind_descriptor_2d_multichannel(tensor.permute(2,0,1),patch_radius=1,dilation=1)


def project(initial, coords):
    """Orthogonal projection to row/column indices on a unit-spaced initial plane."""
    h,w = initial.shape[-2:]
    row = (initial[:,:, -1,0]-initial[:,:,0,0])/(h-1)
    col = (initial[:,:,0,-1]-initial[:,:,0,0])/(w-1)
    basis = torch.stack((row,col),dim=1)
    return torch.einsum('bij,bjhw->bihw',basis,coords-initial[:,:,:1,:1])


@dataclass
class EdgeMind:
    initial: torch.Tensor
    reference: torch.Tensor
    moving: torch.Tensor
    weights: torch.Tensor

    def __call__(self, coords):
        h,w = self.initial.shape[-2:]
        small = F.interpolate(coords,size=self.reference.shape[-2:],mode='bilinear',align_corners=True)
        rc = project(self.initial, small)
        grid = torch.stack((2*rc[:,1]/(w-1)-1,2*rc[:,0]/(h-1)-1),dim=-1)
        sampled = F.grid_sample(self.moving,grid,align_corners=True,padding_mode='border')
        return ((sampled-self.reference).abs().mean(1)*self.weights).sum()


@torch.no_grad()
def prepare(ref,volume,sampler,candidates,stride):
    params = edge_params()
    mask = reference_mask(ref,params)
    grid = lattice(mask.shape,stride)
    target = describe(mask,grid,volume.device)
    dist = distance_transform_edt(~mask)[tuple(grid.round().astype(int).transpose(2,0,1))]
    weights = torch.as_tensor(np.exp(-.5*(dist/32)**2),device=volume.device,dtype=target.dtype)
    weights = weights/weights.sum().clamp_min(1e-12)
    for cand in candidates:
        plane = sampler(volume,cand.initial)[0,0].cpu().numpy()
        edges = ct_edges(plane,params)['edges']
        print(f'Rank {cand.rank}: edge pixels {mask.sum()} / {edges.sum()}')
        cand.edge_term = EdgeMind(cand.initial,target,describe(edges,grid,volume.device),weights)


def contour_pose(ref, volume, pose):
    """Rigid part of an automatic arc similarity, preserving its mapped center."""
    import contour_match as cm
    from estimate_initial_pose import Pose, sample_volume_at_pose
    from scipy.spatial.transform import Rotation
    params = edge_params()
    plane = sample_volume_at_pose(volume,pose,ref.shape)
    result = cm.match(reference_mask(ref,params),ct_edges(plane,params)['edges'])
    A = result['transform']
    center = (np.array(plane.shape)-1)/2
    shift = cm.apply_affine(A,center)-center
    axes = pose.rotation.as_matrix()
    rotation = np.eye(3)
    rotation[:2,:2] = A[:,:2]/np.sqrt(np.linalg.det(A[:,:2]))
    return Pose(pose.center+axes[:,:2]@shift,Rotation.from_matrix(axes@rotation))


def polar_bins(y, x):
    """Ring and interpolated angular indices shared by point and dense contexts."""
    ring = np.searchsorted([8, 16, 32, 64, 128], np.hypot(y, x))
    angle = (np.arctan2(y, x)*6/np.pi) % 12
    angular = np.floor(angle).astype(int)
    return ring, angular, angle-angular


def context_filters(stride, device):
    """Cross-correlation filters for the three outer polar rings."""
    radius = 128//stride
    line = np.arange(-radius,radius+1)*stride
    ring, angle, fraction = polar_bins(*np.meshgrid(line,line,indexing='ij'))
    kernels = np.zeros((3,12,len(line),len(line)),dtype=np.float32)
    r,c = np.where((ring>=2)&(ring<5))
    for shift,weight in [(0,1-fraction),(1,fraction)]:
        kernels[ring[r,c]-2,(angle[r,c]+shift)%12,r,c] = weight[r,c]
    return torch.from_numpy(kernels.reshape(36,1,len(line),len(line))).to(device)


def dense_mind(edges, filters, stride):
    mass = F.avg_pool2d(edges,stride,stride,ceil_mode=True)
    hist = F.conv2d(mass,filters,padding=filters.shape[-1]//2)
    hist = hist.unflatten(1,(3,12))
    freq = hist/hist.sum(2,keepdim=True).clamp_min(1e-6)
    context = torch.sqrt(freq+1e-6).flatten(1,2)
    return mind_descriptor_2d_multichannel(context)


def gradient_energy(image, kernel):
    """Separable Gaussian blur followed by centered spatial differences."""
    k = kernel.numel()//2
    for pad,filt in [((k,k,0,0),kernel),((0,0,k,k),kernel.transpose(-1,-2))]:
        image = F.conv2d(F.pad(image,pad,mode='replicate'),filt)
    row,col = torch.gradient(image,dim=(-2,-1))
    return row.square()+col.square()


@dataclass
class WarpedMind:
    reference: torch.Tensor
    weights: torch.Tensor
    filters: torch.Tensor
    kernel: torch.Tensor
    threshold: torch.Tensor
    stride: int

    def soft_edges(self, warped):
        energy = gradient_energy(warped,self.kernel)
        return energy/(energy+self.threshold)

    def __call__(self, warped):
        moving = dense_mind(self.soft_edges(warped),self.filters,self.stride)
        return ((moving-self.reference).abs().mean(1)*self.weights).sum()


@torch.no_grad()
def prepare_warped(ref, volume, sampler, candidates, stride):
    """Freeze Xenium and scalar CT contrast calibration, never a CT feature map."""
    if not 2 <= stride <= 16:
        raise ValueError('Warped edge MIND requires a stride from 2 to 16')
    params = edge_params()
    mask = reference_mask(ref,params)
    if not mask.any():
        raise ValueError('Xenium has no detected edges')
    device = volume.device
    filters = context_filters(stride,device)
    target = dense_mind(torch.as_tensor(mask,device=device,dtype=torch.float32)[None,None],
                        filters,stride)
    prox = np.exp(-.5*(distance_transform_edt(~mask)/32)**2)
    weights = F.avg_pool2d(torch.as_tensor(prox,device=device,dtype=torch.float32)[None,None],
                           stride,stride,ceil_mode=True)[0,0]
    weights = weights/weights.sum()
    sigma = params.ct_canny_sigma
    k = int(np.ceil(3*sigma))
    g = torch.exp(-.5*(torch.arange(-k,k+1,device=device)/sigma)**2)
    kernel = (g/g.sum()).view(1,1,1,-1)
    for cand in candidates:
        energy = gradient_energy(sampler(volume,cand.initial),kernel)
        threshold = torch.quantile(energy.cpu(),params.ct_canny_quant[1]).to(device)
        if threshold <= 0:
            threshold = energy.mean()
        if not torch.isfinite(threshold) or threshold <= 0:
            raise ValueError('Cannot calibrate edge strength on a constant or invalid CT plane')
        cand.edge_term = WarpedMind(target,weights,filters,kernel,threshold,stride)
