# PyTorch
import torch 
# Ready-made functions
from torch.nn import functional as F

# Project helpers
import commons


# FEATURE MATCHING: compares what the judges see inside, for real and made sound
def feature_loss(fmap_r, fmap_g):
  # Start the total at 0
  loss = 0
  # Each judge
  for dr, dg in zip(fmap_r, fmap_g):
    # Each layer of the judge
    for rl, gl in zip(dr, dg):
      # Real view (no learning from it)
      rl = rl.float().detach()
      # Made view
      gl = gl.float()
      # Add the average difference
      loss += torch.mean(torch.abs(rl - gl))

  # Times 2 (its weight)
  return loss * 2 


# JUDGES' MISTAKE: real should score 1, made should score 0
def discriminator_loss(disc_real_outputs, disc_generated_outputs):
  # Start at 0
  loss = 0
  # List for real mistakes
  r_losses = []
  # List for made mistakes
  g_losses = []
  # Each judge
  for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
    # Score of real sound
    dr = dr.float()
    # Score of made sound
    dg = dg.float()
    # How far the real score is from 1
    r_loss = torch.mean((1-dr)**2)
    # How far the made score is from 0
    g_loss = torch.mean(dg**2)
    # Add both
    loss += (r_loss + g_loss)
    # Remember it
    r_losses.append(r_loss.item())
    # Remember it
    g_losses.append(g_loss.item())

  # Give back the total and the lists
  return loss, r_losses, g_losses


# ADVERSARIAL MISTAKE of the model: it wants the judges to say 1 for made sound
def generator_loss(disc_outputs):
  # Start at 0
  loss = 0
  # List
  gen_losses = []
  # Each judge
  for dg in disc_outputs:
    # Its score
    dg = dg.float()
    # How far from 1
    l = torch.mean((1-dg)**2)
    # Remember it
    gen_losses.append(l)
    # Add it
    loss += l

  # Give back
  return loss, gen_losses


# KULLBACK-LEIBLER MISTAKE: how far the text guess is from the real sound code
def kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
  """
  z_p, logs_q: [b, h, t_t]
  m_p, logs_p: [b, h, t_t]
  """
  # z_p: real sound code after the flow
  z_p = z_p.float()
  # Spread from the audio side
  logs_q = logs_q.float()
  # Average guessed from text
  m_p = m_p.float()
  # Spread guessed from text
  logs_p = logs_p.float()
  # Mask: ignore padding
  z_mask = z_mask.float()

  # Compare the two spreads
  kl = logs_p - logs_q - 0.5
  # Add how far z_p is from the guessed average
  kl += 0.5 * ((z_p - m_p)**2) * torch.exp(-2. * logs_p)
  # Sum over real positions
  kl = torch.sum(kl * z_mask)
  # Average
  l = kl / torch.sum(z_mask)
  # Give it back
  return l
